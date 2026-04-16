# Pi0 / Pi0.5 Compatibility Patches for LeRobot

Patches to make [LeRobot](https://github.com/huggingface/lerobot) **v0.4.4** work with **transformers 4.57+** for Pi0 and Pi0.5 policy training.

Out of the box, `pip install "lerobot[pi0]"` installs transformers 4.57+, but the Pi0/Pi0.5 modeling code in LeRobot 0.4.4 was written against an older transformers API. This causes multiple crashes during training. These patch scripts fix all the incompatibilities.

## The Problem

LeRobot 0.4.4's Pi0/Pi0.5 policies rely on internal PaliGemma and Gemma APIs that changed in transformers 4.46+. Running `lerobot-train` with Pi0 out of the box produces errors like:

```
AttributeError: 'PaliGemmaForConditionalGeneration' object has no attribute 'model'
TypeError: GemmaRMSNorm.forward() got an unexpected keyword argument 'cond'
ImportError: cannot import 'check' from 'transformers.models.siglip'
```

## What the Patches Fix

Both `patch_pi0.py` and `patch_pi05.py` apply the same categories of fixes to their respective policy files:

### 1. SigLIP Check Removal
LeRobot tries to import `transformers.models.siglip.check` which no longer exists in transformers 4.57+. The check is unnecessary — the patch removes it.

### 2. GemmaRMSNorm `cond=` Keyword Argument
LeRobot's custom Gemma layers used an `adarms_cond` mechanism that passed `cond=` to `GemmaRMSNorm.forward()`. In transformers 4.57+, `GemmaRMSNorm` no longer accepts this kwarg. The patch wraps all layernorm calls with a `_layernorm_forward()` helper that introspects whether `cond=` is supported before passing it.

### 3. PaliGemma `.model` Attribute Removal
**Old API** (transformers < 4.46):
```python
paligemma.model  # PaliGemmaModel
paligemma.model.language_model  # GemmaModel
paligemma.model.get_image_features()
```

**New API** (transformers 4.46+):
```python
paligemma.language_model  # GemmaForCausalLM (not GemmaModel!)
paligemma.language_model.model  # GemmaModel
paligemma.get_image_features()  # moved up one level
```

The patch rewrites all references:
- `paligemma.model.language_model.X` → `paligemma.language_model.model.X`
- `paligemma.model.get_image_features` → `paligemma.get_image_features`

### 4. GemmaForCausalLM vs GemmaModel Confusion
Since `paligemma.language_model` is now `GemmaForCausalLM` (a wrapper) instead of `GemmaModel` (the actual model), all direct attribute access needs `.model`:
- `language_model.embed_tokens` → `language_model.model.embed_tokens`
- `language_model.layers[i]` → `language_model.model.layers[i]`
- `language_model.gradient_checkpointing` → `language_model.model.gradient_checkpointing`
- `models = [paligemma.language_model, ...]` → `models = [paligemma.language_model.model, ...]`

### 5. `adarms_cond` in Forward Calls
`GemmaModel.forward()` doesn't accept `adarms_cond=` as a kwarg. The patch strips these arguments from the forward calls.

### 6. (Pi0.5 only) `language_model.forward()` → `language_model.model.forward()`
Pi0.5 calls `self.paligemma.language_model.forward()` expecting `BaseModelOutput`. Since `language_model` is now `GemmaForCausalLM`, calling `.forward()` returns `CausalLMOutput` instead. The patch redirects to `.model.forward()` to get the expected output type.

## Usage

### 1. Install LeRobot with Pi0 support
```bash
apt-get update && apt-get install -y ffmpeg
pip install "lerobot[pi0]"
```

### 2. Apply the patch
```bash
# For Pi0:
python patch_pi0.py

# For Pi0.5:
python patch_pi05.py
```

Each script prints which patches it applied. You should see `SUCCESS` at the end.

### 3. Train
```bash
export HF_TOKEN=hf_your_token_here
bash train_pi0_napkin_fold_runpod.sh
```

## Training Script Details

The included `train_pi0_napkin_fold_runpod.sh` trains Pi0 on a bimanual napkin folding task using an SO-101 robot dataset. Key settings:

| Parameter | Value |
|-----------|-------|
| Base model | `lerobot/pi0_base` (~3B params: PaliGemma 2B + Gemma 300M action expert) |
| Dataset | `RajatDandekar/so101_bimanual_napkin_fold` |
| Batch size | 8 |
| Steps | 30,000 |
| AMP | Enabled |
| Gradient checkpointing | Enabled |
| Save frequency | Every 5,000 steps |
| GPU | A100 80GB (sufficient with gradient checkpointing) |

### Camera Rename Map

The SO-101 bimanual dataset uses camera names that differ from Pi0's expected names. The `--rename_map` flag handles this:

```
left_left_wrist   → left_wrist_0_rgb
right_right_wrist  → right_wrist_0_rgb
right_webcam       → base_0_rgb
```

## Tested Environment

- RunPod with NVIDIA A100-SXM4-80GB
- Python 3.11
- `lerobot==0.4.4`
- `transformers>=4.57`
- CUDA 12.x

## License

MIT
