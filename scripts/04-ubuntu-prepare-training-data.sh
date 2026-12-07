#!/usr/bin/env bash
# Step 4 - run in Ubuntu (WSL).
# Writes SentinelKilnDB as an Ultralytics dataset of oriented boxes. Every image within 2 km of
# Lahore District goes to a separate "lahore" split that training never sees, so the model is
# tested on Lahore honestly; its labelled kilns become a reference list for step 8.
# Takes about 10 minutes and 4 GB of disk.
# Run: bash 04-ubuntu-prepare-training-data.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lahore.env"

"$VENV/bin/python" "$SCRIPTS_DIR/kilns/prepare_dataset.py" \
  --parquet-dir "$WORK_DIR/data/sentinelkilndb" --district "$DISTRICT" --out "$WORK_DIR/dataset"
# Ends with "Dataset: .../dataset.yaml" and the number of images in each split
