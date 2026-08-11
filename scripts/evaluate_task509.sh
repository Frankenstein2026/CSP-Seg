#!/usr/bin/env bash
set -euo pipefail

: "${PRED_DIR:?Set PRED_DIR to the prediction folder}"
: "${GT_DIR:?Set GT_DIR to the ground-truth folder}"
: "${METRICS_DIR:?Set METRICS_DIR to the metrics output folder}"

python -m csp_seg.evaluate \
  --pred-dir "${PRED_DIR}" \
  --gt-dir "${GT_DIR}" \
  --output-dir "${METRICS_DIR}"
