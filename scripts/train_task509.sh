#!/usr/bin/env bash
set -euo pipefail

: "${UNI_WEIGHTS:?Set UNI_WEIGHTS to the UNI ViT-L/16 state dict}"

python -m csp_seg.train \
  --task 509 \
  --fold 1 \
  --uni-weights "${UNI_WEIGHTS}" \
  --epochs 400 \
  --initial-lr 5e-4 \
  --patch-size 512 512 \
  --batch-size 4 \
  --seed 12345 \
  --fp32 \
  --disable-postprocessing
