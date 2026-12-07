# Scripts for the Lahore District brick-kiln study

One file per step, in order. All of them run in Ubuntu, on its own or in WSL2 on Windows. Training (step 5) needs an NVIDIA GPU with a recent driver; the other steps don't.

| Step | File | Time | What it does |
| --- | --- | --- | --- |
| 1 | `01-ubuntu-setup-python.sh` | 5-10 min | Makes a Python environment with PyTorch and Ultralytics, checks for the GPU, runs the self-test |
| 2 | `02-ubuntu-download-scenes.sh` | 5-30 min | Downloads the red, green and blue bands of tiles 43RDQ and 43SDR on 18 Oct, 28 Oct and 7 Nov 2026, about 1.8 GB |
| 3 | `03-ubuntu-download-training-data.sh` | 15-60 min | Downloads SentinelKilnDB (3.75 GB) and the IGP kiln list; with `igp`, only the kiln list |
| 4 | `04-ubuntu-prepare-training-data.sh` | about 10 min | Writes the training dataset, holding out every image near Lahore District |
| 5 | `05-ubuntu-train-detector.sh` | about 6 hours | Trains the kiln detector on the GPU, then tests it on the held-out Lahore images |
| 6 | `06-ubuntu-build-composite.sh` | 5-10 min | Builds the district's cloud-free composite from the three passes (can run during step 5) |
| 7 | `07-ubuntu-detect-kilns.sh` | 1-2 min | Finds the kilns and writes `kilns.csv`, `kilns.geojson` and `kilns.kml`; uses `../model/` if step 5 wasn't run |
| 8 | `08-ubuntu-compare-and-map.sh` | about 1 min | Compares with the published lists, draws the maps and opens them |
| 9 | `09-ubuntu-export-kml.sh` | seconds | Google Earth files of the IGP kilns (found or not) and the detections (in the IGP list or not) |
| 10 | `10-ubuntu-publish-results.sh` | under a minute | After the check by eye: writes the updated kiln list and copies the results, the model and the figures into the repository |

`lahore.env` holds the inputs: the tiles, the three dates, the training settings, the GPU (`DEVICE`, or `"cpu"`) and the confidence used for the kiln list. Everything is downloaded to and written in `~/lahore-kilns`, about 12 GB in all; only step 10 writes into this repository.

## Running them

In Ubuntu, go to this `scripts` folder and run each file with `bash`. Windows drives are under `/mnt/c`:

```bash
cd "/mnt/c/path/to/lahore-brick-kilns/scripts"
bash 01-ubuntu-setup-python.sh
```

Then run the next steps the same way. To use the trained model in `../model/` instead of training one, skip steps 4 and 5 and run step 3 as `bash 03-ubuntu-download-training-data.sh igp`.

## The check by eye

Step 9's `detected_kilns.kml` shows, in yellow, every detection that isn't in the IGP list. Look at each one in Google Earth Pro and record what it is in `checked_detections.csv`:

```
detection_id,verdict,checked_on,how
LHR-0023,kiln,2026-12-07,Google Earth Pro
LHR-0001,not a kiln,2026-12-07,Google Earth Pro
```

Only `detection_id` and `verdict` are read; `verdict` is `kiln` or `not a kiln`. The file holds this study's verdicts on all 69 detections outside the IGP list. Step 10 adds the kilns to the updated list as SPX-LHR-01, SPX-LHR-02 and so on, counts the rest as false detections, and reports any detection outside the list that has no verdict.

## What comes out (in `~/lahore-kilns/results`)

| File | Open it with | Holds |
| --- | --- | --- |
| `kilns.csv` | Excel | One row per kiln: type, confidence, position, size, a Google Maps link |
| `kilns.kml` | Google Earth Pro | The kiln outlines, coloured by type |
| `kilns.geojson` | QGIS, ArcGIS Pro | The same outlines as a GIS layer |
| `kilns_map.html` | A browser | Interactive map with the composite, the detections and both reference lists |
| `kilns_map.png` | Any image viewer | The district with every kiln, for slides and posts |
| `review.html` | A browser | A picture of every detected kiln and every listed kiln that wasn't found |
| `comparison.md` | Any text editor | How the detections compare with the two published lists |
| `kilns_vs_igp.kml` (step 9) | Google Earth Pro | IGP kilns, green if found and red if not, and the detections, cyan if in the IGP list and yellow if not, in folders |
| `igp_kilns.kml`, `igp_not_detected.kml`, `detected_kilns.kml` (step 9) | Google Earth Pro | The same groups as separate files |

The composite is at `~/lahore-kilns/composite/composite_visual.jpg`, with a world file so it lands in the right place in QGIS or ArcGIS Pro. Step 10 copies the small files among these into `../results/` (files over 50 MB never), described in [../results/README.md](../results/README.md).

## Good to know

- Close GPU-heavy Windows apps, such as ArcGIS Pro, before step 5, and keep the laptop plugged in and awake.
- If training stops, `bash 05-ubuntu-train-detector.sh resume` continues from the last epoch.
- If PyTorch runs out of GPU memory, set `BATCH="32"` in `lahore.env`.
- If step 2 says a day has no usable product, pick another clear day from the Sentinel-2 catalogue and change `DATES`.
- To see the kiln list at another confidence, change `REPORT_CONF` and run steps 7 to 9 again. Step 8's comparison table shows several values side by side.
- `kilns/selftest.py` checks the whole pipeline on made-up data in a few seconds. Step 1 runs it.

## The Python code (`kilns/`)

| File | Used by | Does |
| --- | --- | --- |
| `kilnlib.py` | all | The 10 m latitude-longitude grid, patches, polygons, box merging, file writers |
| `fetch_bands.py` | step 2 | Downloads Sentinel-2 L2A bands from the public archive on Google Cloud |
| `prepare_dataset.py` | step 4 | Turns SentinelKilnDB into an Ultralytics oriented-box dataset, holding out Lahore |
| `build_composite.py` | step 6 | Builds the per-pixel median composite on the training images' grid |
| `detect_kilns.py` | step 7 | Runs the model over the district's patches and merges each kiln's boxes into one |
| `compare_and_map.py` | step 8 | Compares with both lists, writes the maps and the review page |
| `export_kml.py` | step 9 | Writes the Google Earth files |
| `publish_results.py` | step 10 | Writes the updated list and the README's results and figures |
| `selftest.py` | step 1 | Runs the pipeline on made-up kilns and checks every result |
