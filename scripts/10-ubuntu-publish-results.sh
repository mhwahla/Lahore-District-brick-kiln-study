#!/usr/bin/env bash
# Step 10 - run in Ubuntu (WSL), after steps 7-9 and the check by eye.
# Builds the updated kiln list: the IGP list's kilns in the district plus the detections marked
# "kiln" in checked_detections.csv. Copies the small result files and the trained model into this
# repository folder, draws the README's figures, and writes the results into README.md.
# The downloads, scenes and dataset (several GB) stay in ~/lahore-kilns and are never copied.
# Run: bash 10-ubuntu-publish-results.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lahore.env"

"$VENV/bin/python" "$SCRIPTS_DIR/kilns/publish_results.py" \
  --repo "$SCRIPTS_DIR/.." --work "$WORK_DIR" --district "$DISTRICT" \
  --checked "$SCRIPTS_DIR/checked_detections.csv" --conf "$REPORT_CONF" --radius-m "$RADIUS_M"

explorer.exe "$(wslpath -w "$SCRIPTS_DIR/..")" || true
