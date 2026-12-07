# The trained kiln detector

`lahore-kilns-yolo11s-obb.pt` (19.7 MB) is the model this study used: a YOLO11s oriented-box detector (Ultralytics 8.4.226), started from Ultralytics' `yolo11s-obb.pt` (pretrained on DOTA v1 aerial images) and fine-tuned for 50 epochs on SentinelKilnDB, with every image within 2 km of Lahore District held out. Its scores are in the [main README](../README.md#the-model). Step 7 uses it when no model has been trained in `~/lahore-kilns`.

| | |
|---|---|
| Input | 128 × 128 pixel RGB patches of Sentinel-2 L2A at 10 m on a latitude-longitude grid, each band stretched from its own minimum to maximum, as SentinelKilnDB's images are |
| Classes | 0 CFCBK (circular fixed-chimney), 1 FCBK (fixed-chimney), 2 Zigzag |
| Output | One oriented box per kiln, with its class and a confidence from 0 to 1; this study counts boxes at 0.40 or more |

The easiest way to use it on a district is to run steps 6 and 7 in [scripts](../scripts/), which cut and stretch the patches the way the model was trained. On a single patch:

```python
from ultralytics import YOLO

model = YOLO("model/lahore-kilns-yolo11s-obb.pt")
result = model.predict("patch.png", imgsz=128, conf=0.40)[0]
print(result.obb.xywhr, result.obb.cls, result.obb.conf)   # centre, size and angle in pixels; class; confidence
```

## Licence

The model is a YOLO11 model, so it is under AGPL-3.0 like Ultralytics YOLO. It was trained on SentinelKilnDB (CC BY-NC 4.0), so it is for research and other non-commercial use only. Credit Ultralytics (Jocher and Qiu, 2024), SentinelKilnDB (Mondal et al., 2025) and Spatialox when you use it.
