#!/usr/bin/env bash
# Step 9 - run in Ubuntu (WSL), after step 7.
# Writes Google Earth files that compare the model's kilns with the Pakistan IGP kiln list:
#   igp_kilns.kml         IGP kilns in the district: green = detected, red = not detected
#   igp_not_detected.kml  only the IGP kilns the model missed
#   detected_kilns.kml    the model's kilns: cyan = also in the IGP list, yellow = not in it
#   kilns_vs_igp.kml      everything in one file, in folders you can switch on and off
# Then opens the results folder; double-click a .kml to open it in Google Earth Pro.
# Run: bash 09-ubuntu-export-kml.sh          (confidence REPORT_CONF from lahore.env)
#      bash 09-ubuntu-export-kml.sh 0.3      (another confidence)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lahore.env"
CONF="${1:-$REPORT_CONF}"

"$VENV/bin/python" "$SCRIPTS_DIR/kilns/export_kml.py" \
  --results "$WORK_DIR/results" --district "$DISTRICT" \
  --pk "$WORK_DIR/data/Brick_Kilns_IGP_PK-Main.csv" --conf "$CONF" --radius-m "$RADIUS_M"

explorer.exe "$(wslpath -w "$WORK_DIR/results")" || true
