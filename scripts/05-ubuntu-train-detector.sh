#!/usr/bin/env bash
# Step 5 - run in Ubuntu (WSL).
# Trains a YOLO11 oriented-box detector on SentinelKilnDB (Lahore held out), then tests it on the
# held-out Lahore images. About 6 hours on a laptop GPU; keep the laptop plugged in and awake.
# Step 6 doesn't need the GPU, so you can run it in a second Ubuntu tab meanwhile.
# Run: bash 05-ubuntu-train-detector.sh            (start training)
#      bash 05-ubuntu-train-detector.sh resume     (continue a training that stopped)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lahore.env"

cd "$WORK_DIR"   # Ultralytics downloads the starting weights here
run="$WORK_DIR/runs/kilns"
if [ "${1:-}" = "resume" ]; then
  "$VENV/bin/yolo" obb train resume model="$run/weights/last.pt"
else
  if [ -f "$WEIGHTS" ]; then
    read -r -p "A trained model is already at $WEIGHTS. Train again and replace it? [y/N] " answer
    [ "$answer" = "y" ] || { echo "Kept the trained model."; exit 0; }
  fi
  "$VENV/bin/yolo" obb train model="$MODEL" data="$WORK_DIR/dataset/dataset.yaml" \
    imgsz="$IMGSZ" epochs="$EPOCHS" batch="$BATCH" patience=15 flipud=0.5 workers=4 \
    device="$DEVICE" project="$WORK_DIR/runs" name=kilns exist_ok=True
fi

echo
echo "Testing on the held-out Lahore images:"
"$VENV/bin/yolo" obb val model="$WEIGHTS" data="$WORK_DIR/dataset/dataset.yaml" split=test \
  imgsz="$IMGSZ" batch="$BATCH" device="$DEVICE" project="$WORK_DIR/runs" name=lahore-test exist_ok=True
# mAP50 is the share of kilns found with a box that overlaps the label by half or more,
# averaged over the kiln types. The training curves are in runs/kilns/results.png.
