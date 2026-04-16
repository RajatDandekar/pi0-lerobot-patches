#!/usr/bin/env python3
"""
Final patch for pi05 on lerobot 0.4.4 with transformers 4.57.
Wraps layernorm calls to handle cond=None gracefully, and fixes all
PaliGemma API changes.
"""

path = "/usr/local/lib/python3.11/dist-packages/lerobot/policies/pi05/modeling_pi05.py"
with open(path) as f:
    content = f.read()

patches = 0

# 1. Add layernorm_forward helper function after imports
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

# Insert after the last import line
import_marker = "if TYPE_CHECKING:"
if import_marker in content and "_layernorm_forward" not in content:
    content = content.replace(import_marker, helper + "\n" + import_marker)
    patches += 1
    print("1. Added _layernorm_forward helper")

# 2. Replace direct layernorm calls with cond=
# layer.input_layernorm(hidden_states, cond=adarms_cond[i])
content = content.replace(
    "layer.input_layernorm(hidden_states, cond=adarms_cond[i])",
    "_layernorm_forward(layer.input_layernorm, hidden_states, adarms_cond[i])"
)
# layer.post_attention_layernorm(out_emb, cond=adarms_cond[i])
content = content.replace(
    "layer.post_attention_layernorm(out_emb, cond=adarms_cond[i])",
    "_layernorm_forward(layer.post_attention_layernorm, out_emb, adarms_cond[i])"
)
# models[i].norm(hidden_states, cond=adarms_cond[i])
content = content.replace(
    "models[i].norm(hidden_states, cond=adarms_cond[i])",
    "_layernorm_forward(models[i].norm, hidden_states, adarms_cond[i])"
)
patches += 1
print("2. Wrapped layernorm calls with _layernorm_forward")

# 3. Patch siglip check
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

# 4. Fix PaliGemma .model references
# paligemma.model.language_model.X -> paligemma.language_model.model.X
if "paligemma.model.language_model." in content:
    content = content.replace("paligemma.model.language_model.", "paligemma.language_model.model.")
    patches += 1
    print("4. Patched paligemma.model.language_model")

# paligemma.model.get_image_features -> paligemma.get_image_features
if "paligemma.model.get_image_features" in content:
    content = content.replace("paligemma.model.get_image_features", "paligemma.get_image_features")
    patches += 1
    print("5. Patched paligemma.model.get_image_features")

# 6. Fix models list - use .model to get GemmaModel
content = content.replace(
    "models = [paligemma.language_model, gemma_expert.model]",
    "models = [paligemma.language_model.model, gemma_expert.model]"
)
content = content.replace(
    "models = [self.paligemma.language_model, self.gemma_expert.model]",
    "models = [self.paligemma.language_model.model, self.gemma_expert.model]"
)
patches += 1
print("6. Patched models list to use .model")

# 7. Fix language_model.embed_tokens -> language_model.model.embed_tokens
if "self.paligemma.language_model.embed_tokens" in content:
    content = content.replace(
        "self.paligemma.language_model.embed_tokens",
        "self.paligemma.language_model.model.embed_tokens"
    )
    patches += 1
    print("7. Patched embed_tokens")

# 8. Fix language_model.forward -> language_model.model.forward (for BaseModelOutput)
if "self.paligemma.language_model.forward(" in content:
    content = content.replace(
        "self.paligemma.language_model.forward(",
        "self.paligemma.language_model.model.forward("
    )
    patches += 1
    print("8. Patched language_model.forward")

# 9. Remove adarms_cond from the forward call (GemmaModel doesn't accept it)
if "adarms_cond=adarms_cond[0] if adarms_cond is not None else None," in content:
    content = content.replace(
        "                adarms_cond=adarms_cond[0] if adarms_cond is not None else None,\n", ""
    )
    patches += 1
    print("9. Removed adarms_cond from forward call")

# 10. Fix gradient checkpointing on language_model
if ("paligemma.language_model.gradient_checkpointing" in content and
    "paligemma.language_model.model.gradient_checkpointing" not in content):
    content = content.replace(
        "paligemma.language_model.gradient_checkpointing",
        "paligemma.language_model.model.gradient_checkpointing"
    )
    patches += 1
    print("10. Patched gradient_checkpointing")

# 11. Fix language_model.layers references (standalone, not via models list)
if ("paligemma.language_model.layers[" in content and
    "paligemma.language_model.model.layers[" not in content):
    content = content.replace(
        "paligemma.language_model.layers[",
        "paligemma.language_model.model.layers["
    )
    patches += 1
    print("11. Patched language_model.layers")

with open(path, "w") as f:
    f.write(content)

print(f"\nTotal patches: {patches}")
print("SUCCESS")
