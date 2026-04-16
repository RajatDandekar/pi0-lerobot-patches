#!/bin/bash
# =============================================================================
# Pi0 Training on RunPod — Bimanual Napkin Folding
# Task: Both arms fold napkin, straighten, smooth wrinkles, second fold, push aside
#
# SETUP ON RUNPOD (run once after pod starts):
#   apt-get update && apt-get install -y ffmpeg
#   pip install "lerobot[pi0]"
#   huggingface-cli login --token $HF_TOKEN
#   python patch_pi0.py   # <-- apply compatibility patches first!
#
# Then run:
#   bash train_pi0_napkin_fold_runpod.sh
#
# NOTE: Pi0 uses PaliGemma 2B + Gemma 300M action expert + flow matching.
#   ~3B params total. A100 80GB is sufficient with gradient checkpointing.
# =============================================================================

# ─── AUTHENTICATE ───────────────────────────────────────────────────────────
# Set HF_TOKEN as an environment variable before running this script
if [ -z "$HF_TOKEN" ]; then
  echo "ERROR: Set HF_TOKEN environment variable first"
  echo "  export HF_TOKEN=hf_your_token_here"
  exit 1
fi
huggingface-cli login --token "$HF_TOKEN" --add-to-git-credential

# ─── CONFIGURATION ──────────────────────────────────────────────────────────
DATASET_REPO_ID="RajatDandekar/so101_bimanual_napkin_fold"
OUTPUT_REPO_ID="RajatDandekar/pi0_bimanual_napkin_fold"

BATCH_SIZE=8
STEPS=30000
# ─────────────────────────────────────────────────────────────────────────────

echo "=== Training Pi0 on bimanual napkin fold dataset ==="
echo "  Dataset:  $DATASET_REPO_ID"
echo "  Output:   $OUTPUT_REPO_ID"
echo "  Batch:    $BATCH_SIZE"
echo "  Steps:    $STEPS"
echo ""

lerobot-train \
  --policy.path=lerobot/pi0_base \
  --policy.repo_id="${OUTPUT_REPO_ID}" \
  --policy.device=cuda \
  --policy.use_amp=true \
  --policy.gradient_checkpointing=true \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --batch_size=${BATCH_SIZE} \
  --steps=${STEPS} \
  --num_workers=4 \
  --save_freq=5000 \
  --log_freq=50 \
  --output_dir=outputs/train/pi0_bimanual_napkin_fold \
  --rename_map='{"observation.images.left_left_wrist": "observation.images.left_wrist_0_rgb", "observation.images.right_right_wrist": "observation.images.right_wrist_0_rgb", "observation.images.right_webcam": "observation.images.base_0_rgb"}'

echo ""
echo "=== Done! Model pushed to Hub: ${OUTPUT_REPO_ID} ==="
