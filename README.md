# Brick kilns in Lahore District, mapped from free satellite imagery

**A Spatialox study** · Hira Rafi · 7 December 2026 · [spatialox.com](https://spatialox.com)

An AI model trained on public kiln labels from across South Asia searched a cloud-free Sentinel-2 composite of Lahore District for brick kilns. Its detections were compared with the published kiln list for Pakistan's Indo-Gangetic Plain (the IGP list, [Hamdani et al. 2025](https://doi.org/10.1038/s41597-025-05148-9)), and every detection that the list doesn't have was checked by eye in Google Earth Pro. The outcome is an updated kiln list for the district, with every file and script needed to repeat the work.

<!-- results:start -->
## Results

**In short**

- The model found **118 of the 184 kilns** the IGP list has in Lahore District (64%), on a Sentinel-2 composite of 18 Oct, 28 Oct and 7 Nov 2026.
- It also found **12 kilns that are not in the IGP list**. Spatialox checked every detection outside the list by eye in Google Earth Pro, and the updated list adds these 12: **196 kilns**. 8 of the 12 are also in SentinelKilnDB's 2023-24 labels.
- **57 of the 187 detections are not kilns**, so 70% of the detections are kilns. Every detection that matched a published list (the IGP list or SentinelKilnDB) was a kiln; all 57 mistakes were in neither list.
- The kiln type is the weak point: of the 30 IGP zigzag kilns it found, the model called 29 FCBK. Use the model to find kilns, not to tell their type.

| | Kilns |
|---|---:|
| IGP list, inside Lahore District | **184** |
| ... found by the model | 118 (64%) |
| ... not found | 66 |
| Model detections (confidence 0.40 or more) | 187 |
| ... in the IGP list (centres within 100 m) | 118 |
| ... not in the IGP list, checked by eye: **brick kilns, added** | **12** |
| ... not in the IGP list, checked by eye: not kilns | 57 |
| **Updated kiln list: the IGP list plus the additions** | **196** |

![Lahore District: the IGP list's kilns found and missed by the model, the kilns added, and the detections that are not kilns](images/results-map.jpg)

Green dots: IGP kilns the model found. Red rings: IGP kilns it missed. Yellow stars: kilns missing from the IGP list, numbered as in the table below. Violet crosses: detections that are not kilns. To look at any of them up close, open [results/lahore-kilns-updated.kml](results/lahore-kilns-updated.kml) and [results/not-kilns.kml](results/not-kilns.kml) in Google Earth Pro.

### The 12 kilns missing from the IGP list

[results/additional-kilns.csv](results/additional-kilns.csv) lists them (also as .geojson and .kml), and [results/additional-kilns-igp-format.csv](results/additional-kilns-igp-format.csv) has them in the IGP file's own columns, ready to add to it.

![The kilns missing from the IGP list on Sentinel-2](images/additional-kilns.png)

| # | Kiln | Detection | Type (model) | Confidence | In SentinelKilnDB | Latitude | Longitude | Look |
|---:|---|---|---|---:|---|---:|---:|---|
| 1 | SPX-LHR-01 | LHR-0023 | FCBK | 0.63 | yes | 31.56310 | 74.55030 | [Google Maps](https://www.google.com/maps/@31.563097,74.550304,400m/data=!3m1!1e3) |
| 2 | SPX-LHR-02 | LHR-0031 | FCBK | 0.62 | yes | 31.30076 | 74.13235 | [Google Maps](https://www.google.com/maps/@31.300760,74.132351,400m/data=!3m1!1e3) |
| 3 | SPX-LHR-03 | LHR-0041 | FCBK | 0.60 | yes | 31.56482 | 74.49729 | [Google Maps](https://www.google.com/maps/@31.564823,74.497288,400m/data=!3m1!1e3) |
| 4 | SPX-LHR-04 | LHR-0048 | FCBK | 0.59 | no | 31.56313 | 74.54022 | [Google Maps](https://www.google.com/maps/@31.563129,74.540222,400m/data=!3m1!1e3) |
| 5 | SPX-LHR-05 | LHR-0055 | FCBK | 0.58 | yes | 31.39473 | 74.40342 | [Google Maps](https://www.google.com/maps/@31.394728,74.403424,400m/data=!3m1!1e3) |
| 6 | SPX-LHR-06 | LHR-0059 | FCBK | 0.57 | no | 31.24815 | 74.24615 | [Google Maps](https://www.google.com/maps/@31.248152,74.246148,400m/data=!3m1!1e3) |
| 7 | SPX-LHR-07 | LHR-0094 | FCBK | 0.53 | no | 31.62721 | 74.47879 | [Google Maps](https://www.google.com/maps/@31.627206,74.478785,400m/data=!3m1!1e3) |
| 8 | SPX-LHR-08 | LHR-0118 | FCBK | 0.49 | yes | 31.58201 | 74.42595 | [Google Maps](https://www.google.com/maps/@31.582006,74.425951,400m/data=!3m1!1e3) |
| 9 | SPX-LHR-09 | LHR-0126 | FCBK | 0.48 | yes | 31.64360 | 74.47957 | [Google Maps](https://www.google.com/maps/@31.643601,74.479574,400m/data=!3m1!1e3) |
| 10 | SPX-LHR-10 | LHR-0174 | FCBK | 0.41 | yes | 31.25021 | 74.23231 | [Google Maps](https://www.google.com/maps/@31.250208,74.232314,400m/data=!3m1!1e3) |
| 11 | SPX-LHR-11 | LHR-0179 | FCBK | 0.41 | yes | 31.27673 | 74.25195 | [Google Maps](https://www.google.com/maps/@31.276728,74.251948,400m/data=!3m1!1e3) |
| 12 | SPX-LHR-12 | LHR-0186 | FCBK | 0.40 | no | 31.62608 | 74.50459 | [Google Maps](https://www.google.com/maps/@31.626076,74.504586,400m/data=!3m1!1e3) |

### What the model mistook for kilns

57 detections are not kilns. They are in [results/not-kilns.csv](results/not-kilns.csv) (also .geojson and .kml), and are worth adding as background examples when the model is trained again. Here are the 8 the model was surest about:

![Detections that the check by eye found are not kilns](images/not-kilns.png)

### Choosing the confidence cut-off

![Detections by confidence: kilns in the IGP list, kilns added, and not kilns](images/confidence.png)

| Confidence | Detections | Kilns | Not kilns | Share that are kilns | Kilns found, of the 196 |
|---:|---:|---:|---:|---:|---:|
| 0.40 or more | 187 | 130 | 57 | 70% | 66% |
| 0.45 or more | 150 | 115 | 35 | 77% | 59% |
| 0.50 or more | 113 | 87 | 26 | 77% | 44% |
| 0.55 or more | 76 | 63 | 13 | 83% | 32% |
| 0.60 or more | 38 | 29 | 9 | 76% | 15% |
| 0.65 or more | 16 | 10 | 6 | 62% | 5% |

A higher cut-off wastes less time on false detections but finds fewer kilns: at 0.55 or more, 83% of the detections are kilns, but they are only 63 of the 196. Going lower finds more of the IGP list (127 of 184 at 0.25) but gives 319 detections to check; the check by eye covered 0.40 and above.

### The 66 IGP kilns the model missed

| What the model has near the kiln | IGP kilns |
|---|---:|
| A detection of confidence 0.40 or more is within 100 m, but it was matched to another IGP kiln | 11 |
| The only detections within 100 m have confidence under 0.40 | 13 |
| The nearest detection is 100-300 m away | 11 |
| No detection of any confidence within 300 m | 31 |

[results/lahore-kilns-updated.csv](results/lahore-kilns-updated.csv) gives the reason and the nearest detection for each one.

11 pairs of IGP points are only 13-38 m apart, closer than one kiln is wide (the model's boxes are about 100 by 50 m). In 8 of these pairs the model found one point and not the other. If a pair is one kiln listed twice, the model's share of the list is a little higher than shown. The updated list keeps every IGP point as published; the pairs are in [results/summary.json](results/summary.json).

### Kiln type

Where a detection matches an IGP kiln, the model gives the IGP list's type for 87 of 118 (74%): 86 of 88 FCBK kilns, but only 1 of 30 zigzag kilns. At 10 m a zigzag kiln and an FCBK look much alike, a long oval or rectangle about 100 m long, while the IGP list was checked on high-resolution imagery. Telling the types apart needs a closer look than Sentinel-2 gives.

### Compared with SentinelKilnDB

SentinelKilnDB labels 157 kilns in the district on 2023-24 imagery; the model never saw them, as every image within 2 km of the district was held out of training. It found 115 of them (73%) on the 2026 composite. The full comparison with both lists is in [results/comparison/](results/comparison/).

All result files are in [results/](results/), described in [results/README.md](results/README.md). Written by step 10 on 2026-12-07.
<!-- results:end -->

## Why brick kilns

- Punjab's environment department made 84,370 visits to brick kilns between 1 January and 18 November 2026, demolishing 1,429 and sealing 968 ([Pakistan Observer](https://pakobserver.net/?p=788704)).
- The province ordered every kiln closed from 15 November to 15 December 2026, and its drone-based smoke monitoring was reported to have failed ([Express Tribune](https://tribune.com.pk/story/2638182/drone-based-smoke-monitoring-fails)).
- A joint survey by EPA Punjab and The Urban Unit counts about 10,394 working kilns ([Express Tribune](https://tribune.com.pk/story/2621873/brick-kiln-crackdown-raises-livelihood-concerns)). The government says about 8,000 have been converted to zigzag technology ([Business Recorder](https://www.brecorder.com/news/40443500)), while reporting from South Punjab found many running a half-converted hybrid ([The Friday Times](https://www.thefridaytimes.com/13-May-2026/zigzag-brick-kilns-hybrid-practices-incomplete-implementation)).

A kiln map made from imagery anyone can download is a way to check such numbers, to find kilns that are on no list, and to decide where inspectors go first.

## How it works

![The eight stages of the study](images/pipeline.png)

1. **Imagery.** Three clear Sentinel-2 passes before the closure, on 18 October, 28 October and 7 November 2026, from tiles 43RDQ and 43SDR (red, green and blue bands at 10 m).
2. **Composite.** The per-pixel median of the three days, which removes haze and smoke seen on only one of them. It is built on the same 10 m latitude-longitude grid as the training images, with the same brightness stretch, so the model sees the district the way it saw its training data.
3. **Patches.** The district is cut into 2,429 overlapping patches of 128 × 128 pixels, as the training images were cut. A kiln seen in several patches is merged into one.
4. **Detector.** A YOLO11 oriented-box model, fine-tuned on [SentinelKilnDB](https://sustainability-lab.github.io/sentinelkilndb) with every image within 2 km of Lahore District held out, so the district is new to it. Oriented boxes follow a kiln's long axis, whichever way it points.
5. **Detections.** Every box with a confidence of 0.40 or more counts as a detection, with its kiln type, size and position.
6. **Comparison.** A detection matches a kiln in the IGP list when their centres are within 100 m, each matched once, closest pairs first. The detections are also compared with SentinelKilnDB's labelled kilns in the district (2023-24 imagery).
7. **Check by eye.** Every detection that isn't in the IGP list was looked at in Google Earth Pro and marked "kiln" or "not a kiln".
8. **Updated list.** The IGP list's kilns in the district, plus the detections the check confirmed.

![Lahore District on Sentinel-2, 28 October 2026, with the district boundary](images/lahore-district-pilot-area.jpg)

## The model

| | |
|---|---|
| Architecture | YOLO11s-OBB (Ultralytics 8.4.226): oriented bounding boxes, 9.7 million parameters, 22.4 GFLOPs |
| Starting weights | `yolo11s-obb.pt`, pretrained by Ultralytics on the DOTA v1 aerial images |
| Training data | SentinelKilnDB: 128 × 128 pixel Sentinel-2 images at 10 m with hand-checked boxes for three kiln types: fixed-chimney (FCBK), circular fixed-chimney (CFCBK) and zigzag |
| Held out | Every image whose centre is within 2 km of Lahore District, kept for the test below |
| Training | 50 epochs at 128 pixels, batch 64, with vertical flips added; 5.8 hours on a laptop NVIDIA Quadro RTX 5000 (16 GB) |
| Weights | [`model/lahore-kilns-yolo11s-obb.pt`](model/), 19.7 MB, used by step 7 when no model is trained |

| Test set | Images | Kilns | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| SentinelKilnDB validation, South Asia | 23,901 | 20,969 | 0.734 | 0.697 | 0.728 | 0.458 |
| Held-out Lahore images, 2023-24 | 212 | 305 | 0.454 | 0.875 | 0.485 | 0.307 |

mAP50 is the share of kilns found with a box that overlaps the label by at least half, averaged over confidence levels and kiln types; precision and recall are given at the confidence that balances them best. On the validation set the three types score alike (mAP50: CFCBK 0.704, FCBK 0.723, zigzag 0.757). On the held-out Lahore images the model finds nearly 9 in 10 labelled kilns, but many of its boxes are wrong or carry the wrong type: FCBK reaches an mAP50 of 0.623, zigzag only 0.347. The district run shows the same weakness, so the model is used here to find kilns, not to tell their type.

## Run it yourself

The [scripts](scripts/) folder has one numbered file per step; [scripts/README.md](scripts/README.md) explains each one. The settings (tiles, dates, training and the confidence cut-off) are in [scripts/lahore.env](scripts/lahore.env). Everything is downloaded to and written in `~/lahore-kilns`; only step 10 writes into this folder.

**You need** Ubuntu, on its own or in WSL2 on Windows 10 or 11 (Windows folders are under `/mnt/c` in Ubuntu). Training needs an NVIDIA GPU; finding kilns with the trained model also works on the CPU if you set `DEVICE="cpu"` in `lahore.env`.

**Quick path: find kilns with the trained model** (about an hour, 5 GB of downloads). In Ubuntu, go to the `scripts` folder of this repository and run:

```bash
bash 01-ubuntu-setup-python.sh               # Python, PyTorch and Ultralytics; runs the self-test
bash 02-ubuntu-download-scenes.sh            # the three Sentinel-2 passes, 1.8 GB
bash 03-ubuntu-download-training-data.sh igp # only the IGP kiln list
bash 06-ubuntu-build-composite.sh            # the district composite
bash 07-ubuntu-detect-kilns.sh               # uses model/lahore-kilns-yolo11s-obb.pt
bash 08-ubuntu-compare-and-map.sh            # comparison with the IGP list, maps
bash 09-ubuntu-export-kml.sh                 # Google Earth files
```

**Full path: train the model yourself** (about 8 hours on a laptop GPU, 12 GB of disk). Run steps 1 to 9 in order, with step 3 run without `igp` so it also downloads SentinelKilnDB (3.75 GB). Step 4 holds out the Lahore images and step 5 trains and tests the model.

**Check the detections and publish.**

1. Open `~/lahore-kilns/results/detected_kilns.kml` in Google Earth Pro. The yellow boxes are the detections that aren't in the IGP list.
2. Look at each one and record your verdict in [scripts/checked_detections.csv](scripts/checked_detections.csv): one row per detection, with `kiln` or `not a kiln` in the `verdict` column.
3. Run `bash 10-ubuntu-publish-results.sh`. It writes the updated list and the other result files into this folder, copies the trained model and the training charts, draws the figures, and writes the results section of this README.

**Another district.** Put its outline in `scripts/lahore-district.geojson` (longitude-latitude), set `TILES` and `DATES` in `lahore.env` to the Sentinel-2 tiles that cover it and three clear days, and run the steps again. Training again (steps 4 and 5) keeps the new district out of the training images, for an honest test.

## What's in this repository

```
README.md               this study
images/                 the figures in this README
results/                every result file, described in results/README.md
  lahore-kilns-updated.*     the updated kiln list (.csv, .geojson, .kml)
  additional-kilns.*         the kilns missing from the IGP list, with their outlines
  additional-kilns-igp-format.csv   the same kilns in the IGP file's own columns
  not-kilns.*                the detections that are not kilns
  summary.json               every number in this README
  detections/                the model's output (step 7)
  comparison/                the comparison with both kiln lists (step 8)
  google-earth/              the comparison as Google Earth files (step 9)
  maps/                      an interactive map and a map picture of the district (step 8)
  composite/                 the 10 m composite, with a world file for QGIS or ArcGIS Pro (step 6)
  training/                  training curves and test results (step 5)
model/                  the trained detector, described in model/README.md
scripts/                the ten steps, their settings and the Python code
```

The Sentinel-2 scenes, SentinelKilnDB and the training dataset (about 12 GB) aren't included; the scripts download them.

## Limits

- **10 m pixels.** Sentinel-2 shows a kiln's outline and yard, not its chimney or how it is fired. The model's kiln type is unreliable, and a zigzag shape wouldn't prove a kiln is run properly anyway.
- **One composite.** It shows where kilns stand in October and November 2026, not whether they were firing. Telling working kilns from idle ones takes a series of passes and checks on the ground.
- **False detections.** About a third of the detections at 0.40 are not kilns. The ones pictured above are bright roofs and bare plots about the size of a kiln, so a check by eye stays part of the method.
- **What the check covered.** The check by eye covered the detections that aren't in the IGP list. The IGP list's own kilns were taken as correct and not checked again.
- **The list version.** The comparison uses version 1 of the IGP dataset (Zenodo record [14038648](https://doi.org/10.5281/zenodo.14038648), November 2024), the file step 3 downloads. Version 3 was published in December 2025 ([record 17897579](https://zenodo.org/records/17897579)); comparing with it is a natural next step.
- **Leads, not evidence.** The team behind SentinelKilnDB note, in a related paper, that such detections aren't meant for direct enforcement or punitive action against individuals. Check a kiln on the ground before acting on it.

## Licences

- **SentinelKilnDB** is CC BY-NC 4.0: research and other non-commercial use only. The model in `model/` was trained on it and carries that limit.
- **Ultralytics YOLO** is AGPL-3.0, and so are models trained with it. A commercial or closed product needs an Ultralytics Enterprise License, or a detector under a permissive licence.
- **The IGP list** is CC BY 4.0. The updated list contains it, so credit Hamdani et al. (2025) when you use it.
- **Sentinel-2** data is free and open under the Copernicus licence: "Contains modified Copernicus Sentinel data 2026". The district outline is from OpenStreetMap (ODbL).

## Credits and sources

- Glenn Jocher and Jing Qiu, [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), 2024 (AGPL-3.0); [oriented-box detection](https://docs.ultralytics.com/tasks/obb/).
- Gui-Song Xia et al., [DOTA: A Large-scale Dataset for Object Detection in Aerial Images](https://captain-whu.github.io/DOTA/), CVPR 2018: the starting weights' pretraining data.
- Mondal et al., [SentinelKilnDB: A Large-Scale Dataset and Benchmark for OBB Brick Kiln Detection in South Asia Using Satellite Imagery](https://nips.cc/virtual/2025/poster/121530), NeurIPS 2025. Data: [Hugging Face](https://huggingface.co/datasets/SustainabilityLabIITGN/SentinelKilnDB).
- Hamdani, Zakir, Kushwaha, Fatima and Sheikh, [Brick Kiln Dataset for Pakistan's IGP Region Using AI](https://doi.org/10.1038/s41597-025-05148-9), Scientific Data 12, 830 (2025). Data: [Zenodo](https://doi.org/10.5281/zenodo.14038648).
- Patel et al., [Space to Policy: Scalable Brick Kiln Detection and Automatic Compliance Monitoring with Geospatial Data](https://arxiv.org/abs/2412.04065).
- Copernicus Sentinel-2 data from the public archive on Google Cloud (the run) and [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a) (the pictures).
- Lahore District boundary: [OpenStreetMap](https://www.openstreetmap.org/relation/16117666) contributors.

## About Spatialox

[Spatialox](https://spatialox.com) is a geospatial company in Islamabad, Pakistan, working in GIS mapping, drone imaging, topographic surveys, remote sensing, cartography and 3D reality capture. More of our work is on the [GIS Beats blog](https://spatialox.com/pages/blog).

To cite this study: Spatialox (2026), *Brick kilns in Lahore District, mapped from free satellite imagery*, https://spatialox.com.
