#!/usr/bin/env bash
# Step 1 - run in Ubuntu (WSL).
# Makes a Python environment for the pilot (PyTorch, Ultralytics, pyarrow), checks whether PyTorch
# can use the GPU, and runs the self-test on made-up data. The first run downloads about 3 GB.
# No Docker needed: the GPU works through the Windows driver set up for the Karachi run.
# Run: bash 01-ubuntu-setup-python.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lahore.env"

if ! command -v uv > /dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
[ -f "$HOME/.local/bin/env" ] && source "$HOME/.local/bin/env"

mkdir -p "$WORK_DIR"
[ -x "$VENV/bin/python" ] || uv venv --python 3.12 "$VENV"
uv pip install --python "$VENV/bin/python" ultralytics pyarrow pandas

"$VENV/bin/python" - <<'PY'
import cv2, torch, ultralytics
print(f"PyTorch {torch.__version__}, Ultralytics {ultralytics.__version__}, OpenCV {cv2.__version__}")
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("PyTorch can't see a GPU. Training (step 5) needs one: check that nvidia-smi works in Ubuntu.\n"
          "Without a GPU you can still find kilns with the shared model: set DEVICE=\"cpu\" in lahore.env.")
PY

"$VENV/bin/python" "$SCRIPTS_DIR/kilns/selftest.py"   # ends with "Self-test passed"
