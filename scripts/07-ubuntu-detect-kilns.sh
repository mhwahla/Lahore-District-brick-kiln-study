#!/usr/bin/env bash
# Step 7 - run in Ubuntu (WSL).
# Runs the trained detector over the district: about 2,400 overlapping patches, a minute or two.
# Writes kilns.csv, kilns.geojson and kilns.kml (open it in Google Earth Pro) to the results folder.
# Uses the model from step 5, or the shared model in ../model if step 5 wasn't run.
# Run: bash 07-ubuntu-detect-kilns.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lahore.env"

weights="$WEIGHTS"
shared="$SCRIPTS_DIR/../model/lahore-kilns-yolo11s-obb.pt"
if [ ! -f "$weights" ] && [ -f "$shared" ]; then
  weights="$shared"
  echo "No model trained here; using the shared model: $shared"
fi

"$VENV/bin/python" "$SCRIPTS_DIR/kilns/detect_kilns.py" \
  --composite "$WORK_DIR/composite" --weights "$weights" --district "$DISTRICT" \
  --out "$WORK_DIR/results" --report-conf "$REPORT_CONF" --device "$DEVICE"
