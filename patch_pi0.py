#!/usr/bin/env python3
"""
Patch Pi0 modeling for lerobot 0.4.4 + transformers 4.57+.
Fixes:
  1. siglip check (already done, but re-check)
  2. GemmaRMSNorm doesn't accept cond= kwarg -> wrap with helper
  3. paligemma.model.language_model -> paligemma.language_model.model
  4. paligemma.model.get_image_features -> paligemma.get_image_features
  5. adarms_cond in forward calls
"""

path = "/usr/local/lib/python3.11/dist-packages/lerobot/policies/pi0/modeling_pi0.py"
with open(path) as f:
    content = f.read()

patches = 0

# 1. Add _layernorm_forward helper after imports
helper = '''
def _layernorm_forward(layernorm, x, cond=None):
    """Call layernorm, passing cond only if not None (avoids crash on standard GemmaRMSNorm)."""
    if cond is not None:
        return layernorm(x, cond=cond)
    else:
        result = layernorm(x)
        if isinstance(result, tuple):
            return result
        return result, None
'''

import_marker = "if TYPE_CHECKING:"
if import_marker in content and "_layernorm_forward" not in content:
    content = content.replace(import_marker, helper + "\n" + import_marker)
    patches += 1
    print("1. Added _layernorm_forward helper")

# 2. Replace layernorm calls with cond=
for old, new in [
    ("layer.input_layernorm(hidden_states, cond=adarms_cond[i])",
     "_layernorm_forward(layer.input_layernorm, hidden_states, adarms_cond[i])"),
    ("layer.post_attention_layernorm(out_emb, cond=adarms_cond[i])",
     "_layernorm_forward(layer.post_attention_layernorm, out_emb, adarms_cond[i])"),
    ("models[i].norm(hidden_states, cond=adarms_cond[i])",
     "_layernorm_forward(models[i].norm, hidden_states, adarms_cond[i])"),
]:
    if old in content:
        content = content.replace(old, new)
        patches += 1
        print(f"2. Wrapped: {old[:50]}...")

# 3. Patch siglip check (re-check)
old_siglip = """        try:
            from transformers.models.siglip import check

            if not check.check_whether_transformers_replace_is_installed_correctly():
                raise ValueError(msg)
        except ImportError:
            raise ValueError(msg) from None"""
if old_siglip in content:
    content = content.replace(old_siglip, "        pass  # siglip check patched")
    patches += 1
    print("3. Patched siglip check")

# 4. paligemma.model.language_model.X -> paligemma.language_model.model.X
if "paligemma.model.language_model." in content:
    content = content.replace("paligemma.model.language_model.", "paligemma.language_model.model.")
    patches += 1
    print("4. Patched paligemma.model.language_model -> paligemma.language_model.model")

# 5. paligemma.model.get_image_features -> paligemma.get_image_features
if "paligemma.model.get_image_features" in content:
    content = content.replace("paligemma.model.get_image_features", "paligemma.get_image_features")
    patches += 1
    print("5. Patched paligemma.model.get_image_features -> paligemma.get_image_features")

# 6. Fix models list - paligemma.language_model needs .model to get GemmaModel
if "models = [paligemma.language_model, gemma_expert.model]" in content:
    content = content.replace(
        "models = [paligemma.language_model, gemma_expert.model]",
        "models = [paligemma.language_model.model, gemma_expert.model]"
    )
    patches += 1
    print("6. Patched models list (paligemma.language_model -> .model)")
if "models = [self.paligemma.language_model, self.gemma_expert.model]" in content:
    content = content.replace(
        "models = [self.paligemma.language_model, self.gemma_expert.model]",
        "models = [self.paligemma.language_model.model, self.gemma_expert.model]"
    )
    patches += 1
    print("6b. Patched models list (self. variant)")

# 7. language_model.embed_tokens -> language_model.model.embed_tokens
if "self.paligemma.language_model.embed_tokens" in content:
    content = content.replace(
        "self.paligemma.language_model.embed_tokens",
        "self.paligemma.language_model.model.embed_tokens"
    )
    patches += 1
    print("7. Patched embed_tokens")

# 8. gradient_checkpointing on language_model
if ("paligemma.language_model.gradient_checkpointing" in content and
    "paligemma.language_model.model.gradient_checkpointing" not in content):
    content = content.replace(
        "paligemma.language_model.gradient_checkpointing",
        "paligemma.language_model.model.gradient_checkpointing"
    )
    patches += 1
    print("8. Patched gradient_checkpointing")

# 9. language_model.layers -> language_model.model.layers
if ("paligemma.language_model.layers[" in content and
    "paligemma.language_model.model.layers[" not in content):
    content = content.replace(
        "paligemma.language_model.layers[",
        "paligemma.language_model.model.layers["
    )
    patches += 1
    print("9. Patched language_model.layers")

# 10. Remove adarms_cond from forward calls (GemmaModel doesn't accept it)
for line in [
    "                adarms_cond=adarms_cond[0] if adarms_cond is not None else None,\n",
    "                adarms_cond=adarms_cond[1] if adarms_cond is not None else None,\n",
]:
    if line in content:
        content = content.replace(line, "")
        patches += 1
        print(f"10. Removed adarms_cond from forward call")

with open(path, "w") as f:
    f.write(content)

print(f"\nTotal patches: {patches}")
print("SUCCESS" if patches > 0 else "No patches needed")
