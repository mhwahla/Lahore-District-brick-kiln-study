# Results of the Lahore District run

A Sentinel-2 composite of 18 Oct, 28 Oct and 7 Nov 2026; detections at confidence 0.40 or more; a detection matches a kiln in the IGP list when their centres are within 100 m. Every number in the [main README](../README.md#results) is in [summary.json](summary.json). Coordinates are WGS 84 longitude and latitude (EPSG:4326).

## The updated kiln list

| File | Holds |
|---|---|
| [lahore-kilns-updated.csv](lahore-kilns-updated.csv) | 196 kilns: the IGP list's 184 kilns in the district and the 12 added. Opens in Excel. |
| [lahore-kilns-updated.geojson](lahore-kilns-updated.geojson) | The same as points, for QGIS or ArcGIS Pro |
| [lahore-kilns-updated.kml](lahore-kilns-updated.kml) | The same for Google Earth Pro: IGP kilns the model found (green) and missed (red), and the kilns added (yellow, with the model's box) |
| [additional-kilns.csv](additional-kilns.csv), [.geojson](additional-kilns.geojson), [.kml](additional-kilns.kml) | The 12 kilns missing from the IGP list, SPX-LHR-01 to SPX-LHR-12, with the model's box, type, confidence and size, and their SentinelKilnDB id where it has one |
| [additional-kilns-igp-format.csv](additional-kilns-igp-format.csv) | The same 12 in the IGP file's own columns, to append to it. The model doesn't estimate schools, hospitals or population within 1 km, so those columns are empty |
| [not-kilns.csv](not-kilns.csv), [.geojson](not-kilns.geojson), [.kml](not-kilns.kml) | The 57 detections that the check by eye found are not kilns: background examples for the next training round |
| [summary.json](summary.json) | Every count in the README, the additions, the not-kilns, the results at each confidence level, and the pairs of IGP points less than 40 m apart |

Columns of `lahore-kilns-updated.csv`:

| Column | Meaning |
|---|---|
| `kiln_id` | The IGP list's id (BKP-...) or, for a kiln added by this study, SPX-LHR-01 to SPX-LHR-12 |
| `source` | The IGP list (Hamdani et al. 2025), or added by Spatialox after the check by eye |
| `type` | FCBK or Zigzag: the IGP list's type, or the model's type for an added kiln |
| `lat`, `lon` | Position |
| `found_by_model` | yes or no, at confidence 0.40 or more |
| `detection_id`, `detection_type`, `detection_confidence`, `distance_m` | The matching detection and how far its centre is from the listed kiln. For a kiln the model missed: the nearest detection of any confidence, marked "(nearest)" |
| `note` | For a kiln the model missed, what the model has near it |
| `google_maps` | The place on Google Maps' satellite view |

## What each step wrote

| Folder | Files | Step | Holds |
|---|---|---|---|
| [detections/](detections/) | `kilns.csv`, `kilns.geojson`, `kilns.kml` | 7 | The 187 detections at 0.40 or more: id, type, confidence, position, size, Google Maps link |
| | `kilns_all.geojson` | 7 | All 484 detections at 0.15 or more, for comparisons at other cut-offs |
| | `detect_summary.json` | 7 | Days, tiles, patches, boxes and detections by type |
| [comparison/](comparison/) | `comparison.md`, `comparison.json` | 8 | How many kilns of each list the model found, at five confidence levels |
| | `detections_compared.csv` | 8 | Each detection with its match in SentinelKilnDB and in the IGP list |
| | `references_not_found.csv` | 8 | The listed kilns that no detection matched |
| [google-earth/](google-earth/) | `kilns_vs_igp.kml` | 9 | IGP kilns found (green) and missed (red), and detections in the IGP list (cyan) or not (yellow), in folders |
| | `igp_kilns.kml`, `igp_not_detected.kml`, `detected_kilns.kml` | 9 | The same groups as separate files |
| [maps/](maps/) | `kilns_map.html` | 8 | An interactive map with the composite, the detections and both lists. Open it in a browser, with `composite_preview.jpg` beside it |
| | `kilns_map.png` | 8 | The district with every detection |
| composite/ | `composite_visual.jpg`, `.jgw`, `.prj`, `grid.json` | 6 | The 10 m composite (7,479 × 5,976 pixels) with a world file, so it opens in place in QGIS or ArcGIS Pro |
| training/ | `results.csv`, `results.png`, curves, `lahore-test/` | 5 | The training log and curves, and the test on the held-out Lahore images |

`composite/` and `training/` come from the computer that ran steps 5 and 6: step 10 copies them there. `comparison.md`, `comparison.json` and `detections_compared.csv` were written by step 8 before it read the IGP list's "ZZ" as zigzag, so they show the IGP types as FCBK and ZZ, and count 86 rather than 87 matching kiln types; running step 8 again updates them.

Sentinel-2 imagery: contains modified Copernicus Sentinel data 2026. IGP list: Hamdani et al. 2025, CC BY 4.0. SentinelKilnDB: CC BY-NC 4.0.
