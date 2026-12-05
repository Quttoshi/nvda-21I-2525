#!/bin/sh
set -e
mkdir -p "$STATE_PATH" "$EVIDENCE_PATH"
# Restore the dataset from the packaged DVC cache when the mounted file is missing.
if [ ! -f "$DATASET_PATH" ]; then
  echo "DATASET_PATH $DATASET_PATH missing; restoring from packaged DVC cache"
  python /app/scripts/dvc_restore.py /app/data/nvda.csv.dvc /app/dvc_store "$STATE_PATH/dataset/nvda.csv"
  export DATASET_PATH="$STATE_PATH/dataset/nvda.csv"
fi
exec "$@"
