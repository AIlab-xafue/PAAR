#!/usr/bin/env bash
set -e

ROOT="/path/to/project_gujia"
PYTHON="${PYTHON:-python}"
DATA_PATH="$ROOT/data/final/dataset_2025_base.csv"
PRICE_PRED_DIR="$ROOT/results/thesis_pipeline/b3_lstm"
HEAD_PRED_DIR="$ROOT/results/thesis_pipeline/a6_headtail"
EVID_PRED_DIR="$ROOT/results/thesis_pipeline/a6_evidence"
OUTPUT_DIR="$ROOT/results/thesis_pipeline/safe_meta_ensemble_b3_lstm"
SRC_DIR="$ROOT/code/thesis_pipeline/src"

"$PYTHON" "$SRC_DIR/train_safe_meta_ensemble.py" \
  --data_path "$DATA_PATH" \
  --price_pred_dir "$PRICE_PRED_DIR" \
  --head_pred_dir "$HEAD_PRED_DIR" \
  --evid_pred_dir "$EVID_PRED_DIR" \
  --output_dir "$OUTPUT_DIR"
