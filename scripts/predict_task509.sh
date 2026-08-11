#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_FOLDER:?Set MODEL_FOLDER to the CSP-Seg nnU-Net model folder}"
: "${INPUT_FOLDER:?Set INPUT_FOLDER to the four-channel NIfTI input folder}"
: "${OUTPUT_FOLDER:?Set OUTPUT_FOLDER to the prediction output folder}"

python -m csp_seg.predict \
  --model-folder "${MODEL_FOLDER}" \
  --input-folder "${INPUT_FOLDER}" \
  --output-folder "${OUTPUT_FOLDER}" \
  --fold 1 \
  --checkpoint best \
  --overwrite
