#!/usr/bin/env bash
# Step 3 - run in Ubuntu (WSL).
# Downloads the training labels and the kiln list used for checking (about 3.75 GB):
#  - SentinelKilnDB from Hugging Face: 114,300 Sentinel-2 images with 62,671 hand-checked kilns
#    across South Asia (CC BY-NC 4.0: research and other non-commercial use only).
#  - The Brick Kiln Dataset for Pakistan's IGP Region from Zenodo: about 11,000 kiln locations
#    with their type (CC BY 4.0).
# If the connection drops, run it again: curl resumes the parquet files where they stopped.
# Run: bash 03-ubuntu-download-training-data.sh       (both: needed to train, step 5)
#      bash 03-ubuntu-download-training-data.sh igp   (only the IGP list: enough with the shared model)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lahore.env"
mkdir -p "$WORK_DIR/data"

if [ "${1:-}" != "igp" ]; then

dest="$WORK_DIR/data/sentinelkilndb"
mkdir -p "$dest"
base="https://huggingface.co/datasets/SustainabilityLabIITGN/SentinelKilnDB/resolve/main"
auth=()
[ -z "$HF_TOKEN" ] || auth=(-H "Authorization: Bearer $HF_TOKEN")

declare -A size=([train]=2351086566 [val]=783379148 [test]=608368722)   # bytes, as published
for split in train val test; do
  file="$dest/$split.parquet"
  if [ -f "$file" ] && [ "$(stat -c %s "$file")" = "${size[$split]}" ]; then
    echo "$split.parquet is complete"
    continue
  fi
  echo "Downloading $split.parquet ($(( ${size[$split]} / 1000000 )) MB)"
  curl -L --fail --retry 5 --retry-delay 5 -C - "${auth[@]}" -o "$file" "$base/$split/$split.parquet"
  [ "$(stat -c %s "$file")" = "${size[$split]}" ] ||
    echo "Note: $split.parquet is $(stat -c %s "$file") bytes, not ${size[$split]}. If the dataset was updated, that's fine."
done
fi

curl -L --fail --retry 5 -o "$WORK_DIR/data/Brick_Kilns_IGP_PK-Main.csv" \
  "https://zenodo.org/api/records/14038648/files/Brick_Kilns_IGP_PK-Main.csv/content"
echo
head -n 3 "$WORK_DIR/data/Brick_Kilns_IGP_PK-Main.csv"
echo "Saved to $WORK_DIR/data"
