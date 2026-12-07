#!/usr/bin/env bash
# Step 2 - run in Ubuntu (WSL).
# Lists, then downloads the red, green and blue 10 m bands of the two tiles on the three days
# from the public Sentinel-2 archive on Google Cloud (no account): about 1.8 GB.
# If the connection drops, run it again: finished files are skipped.
# Run: bash 02-ubuntu-download-scenes.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lahore.env"

# shellcheck disable=SC2086  # TILES and DATES are lists
"$VENV/bin/python" "$SCRIPTS_DIR/kilns/fetch_bands.py" "$WORK_DIR/scenes" --tiles $TILES --dates $DATES --list

echo
echo "Expect 6 lines starting with 'ok' (2 tiles x 3 days). 'skip' lines are partial passes at a swath edge."
read -r -p "Download them now? [y/N] " answer
[ "$answer" = "y" ] || { echo "Nothing downloaded. Change DATES in lahore.env and run again."; exit 0; }

# shellcheck disable=SC2086
"$VENV/bin/python" "$SCRIPTS_DIR/kilns/fetch_bands.py" "$WORK_DIR/scenes" --tiles $TILES --dates $DATES
