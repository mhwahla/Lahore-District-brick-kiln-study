#!/usr/bin/env bash
# Step 8 - run in Ubuntu (WSL).
# Compares the detections with the two older kiln lists, writes comparison.md, and draws
# kilns_map.html (interactive), kilns_map.png and review.html (a picture of every kiln).
# Then opens the map and the review page in Windows.
# Run: bash 08-ubuntu-compare-and-map.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lahore.env"

"$VENV/bin/python" "$SCRIPTS_DIR/kilns/compare_and_map.py" \
  --results "$WORK_DIR/results" --composite "$WORK_DIR/composite" --district "$DISTRICT" \
  --skdb "$WORK_DIR/dataset/lahore_reference_sentinelkilndb.geojson" \
  --pk "$WORK_DIR/data/Brick_Kilns_IGP_PK-Main.csv" \
  --report-conf "$REPORT_CONF" --radius-m "$RADIUS_M"

for page in kilns_map.html review.html; do
  explorer.exe "$(wslpath -w "$WORK_DIR/results/$page")" || true
done
echo "Results: $WORK_DIR/results  (in Windows: $(wslpath -w "$WORK_DIR/results" 2>/dev/null || echo "\\\\wsl.localhost\\..."))"
