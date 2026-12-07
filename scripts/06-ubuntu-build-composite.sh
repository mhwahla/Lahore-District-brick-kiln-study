#!/usr/bin/env bash
# Step 6 - run in Ubuntu (WSL).
# Builds the district's cloud-free composite: the per-pixel median of the three days, on the same
# 10 m latitude-longitude grid as SentinelKilnDB's images. Also writes composite_visual.jpg with a
# world file, so it opens in QGIS or ArcGIS Pro in the right place. About 5-10 minutes, 2 GB of memory.
# Run: bash 06-ubuntu-build-composite.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lahore.env"

"$VENV/bin/python" "$SCRIPTS_DIR/kilns/build_composite.py" \
  --scenes "$WORK_DIR/scenes" --district "$DISTRICT" --out "$WORK_DIR/composite"
# Expect "the tiles cover 100.00% of the district" and a composite with 100% data
