#!/usr/bin/env bash
# Executa avaliação em splits (usa o pen.py em modo --no-train)
set -euo pipefail
PYTHON=/home/zero/Vídeos/.venv/bin/python
OUT_PREFIX="eval_"

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <split-dir> [checkpoint]"
  echo "Example: $0 data_splits production_modelbest_model_ts.pt"
  exit 1
fi
SPLIT_DIR=$1
CKPT=${2:-}

# Validate files
for f in train.csv val.csv test.csv; do
  if [ ! -f "$SPLIT_DIR/$f" ]; then
    echo "Missing $SPLIT_DIR/$f" >&2
    exit 2
  fi
done

# Evaluate val and test splits
for s in val test; do
  prefix="$OUT_PREFIX${s}_"
  cmd=("$PYTHON" pen.py "--csv" "$SPLIT_DIR/$s.csv" "--no-train" "--save-prefix" "$prefix")
  if [ -n "$CKPT" ]; then
    cmd+=("--resume" "$CKPT")
  fi
  echo "Running: ${cmd[*]}"
  "${cmd[@]}"
done

echo "Evaluations finished. Reports: ${OUT_PREFIX}val_evaluation_report.json  ${OUT_PREFIX}test_evaluation_report.json"
