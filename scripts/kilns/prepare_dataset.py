#!/usr/bin/env python3
"""Turn SentinelKilnDB into an Ultralytics oriented-box dataset, holding out Lahore.

    prepare_dataset.py --parquet-dir DIR --district lahore-district.geojson --out DATASET_DIR

SentinelKilnDB (Hugging Face: SustainabilityLabIITGN/SentinelKilnDB, CC BY-NC 4.0) holds
128 x 128 pixel Sentinel-2 images named by their centre, "lat_lon.png", with YOLO oriented-box
labels for three kiln types. Every image whose centre lies in Lahore District, or within
--buffer-km of it, goes to a separate "lahore" split that training never sees; the rest keep
their original split (the original test split joins training). The labelled kilns of the
held-out images are also written as lahore_reference_sentinelkilndb.geojson, one polygon per
kiln, so the district run can be compared with them.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter

import numpy as np

import kilnlib as K

SPLIT_FOR = {"train": "train", "val": "val", "test": "train"}
NAME_RE = re.compile(r"^(-?\d+\.\d+)_(-?\d+\.\d+)\.png$")


def clean_label(line: str):
    """One label line as (class id, 8 normalised coordinates), or None if it can't be read."""
    tokens = line.replace(",", " ").split()
    if len(tokens) != 9:
        return None
    head = tokens[0]
    try:
        cls = int(float(head))
    except ValueError:
        cls = K.NAME_TO_ID.get(head.lower())
    if cls not in K.CLASS_NAMES:
        return None
    try:
        coords = np.array([float(t) for t in tokens[1:]], dtype=np.float64)
    except ValueError:
        return None
    if coords.max() > 1.5:  # pixel coordinates
        coords = coords / K.PATCH
    return cls, np.clip(coords, 0.0, 1.0)


def label_to_lonlat(coords, lat_c: float, lon_c: float):
    """Normalised label corners to longitude and latitude.

    SentinelKilnDB's tile_processing.py takes the image bounds from the upper-left corner of its
    first pixel to the lower-right corner of the pixel after its last, so the normalised
    coordinates span 129 pixels around a centre 64.5 pixels from that corner.
    """
    span = (K.PATCH + 1) * K.RES_DEG
    lon_min = lon_c - (K.PATCH + 1) / 2 * K.RES_DEG
    lat_max = lat_c + (K.PATCH + 1) / 2 * K.RES_DEG
    xy = coords.reshape(4, 2)
    return lon_min + xy[:, 0] * span, lat_max - xy[:, 1] * span


def convert(rows, out_dir: str, polys, buffer_m: float):
    """Write images and labels. rows yields (source split, image name, PNG bytes, label lines)."""
    w, s, e, n = K.polygons_bounds(polys)
    pad = buffer_m / 90000.0 + 0.02
    counts = Counter()
    kilns = Counter()
    references = []
    for split in ("train", "val", "lahore"):
        os.makedirs(os.path.join(out_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "labels", split), exist_ok=True)
    for src_split, name, png, labels in rows:
        m = NAME_RE.match(name)
        if not m:
            counts["unreadable name"] += 1
            continue
        lat_c, lon_c = float(m.group(1)), float(m.group(2))
        near = False
        if w - pad <= lon_c <= e + pad and s - pad <= lat_c <= n + pad:
            near = bool(K.points_in_polygons(lon_c, lat_c, polys)[0]) or \
                float(K.distance_to_outline_m(lon_c, lat_c, polys)[0]) <= buffer_m
        split = "lahore" if near else SPLIT_FOR[src_split]
        stem = f"{src_split}_{name[:-4]}"
        with open(os.path.join(out_dir, "images", split, stem + ".png"), "wb") as f:
            f.write(png)
        cleaned = [c for c in (clean_label(line) for line in (labels or [])) if c is not None]
        if cleaned:
            with open(os.path.join(out_dir, "labels", split, stem + ".txt"), "w", encoding="utf-8") as f:
                for cls, coords in cleaned:
                    f.write(f"{cls} " + " ".join(f"{v:.6f}" for v in coords) + "\n")
        counts[split] += 1
        for cls, coords in cleaned:
            kilns[(split, K.CLASS_NAMES[cls])] += 1
            if split == "lahore":
                lon, lat = label_to_lonlat(coords, lat_c, lon_c)
                edge = float(min(coords[0::2].min(), 1 - coords[0::2].max(), coords[1::2].min(), 1 - coords[1::2].max()))
                references.append({"cls": K.CLASS_NAMES[cls], "lon": lon, "lat": lat, "edge": edge, "image": name})
    return counts, kilns, references


def dedupe_references(references, polys):
    """One polygon per kiln: overlapping images label the same kiln up to four times."""
    if not references:
        return []
    w, s, e, n = K.polygons_bounds(polys)
    lon_ref, lat_ref = (w + e) / 2, (s + n) / 2
    polys_m = np.array([np.stack(K.to_local_m(r["lon"], r["lat"], lon_ref, lat_ref), axis=1) for r in references])
    keep, _ = K.greedy_merge(polys_m, [r["edge"] for r in references], iou_thr=0.3, contain_thr=0.6)
    features = []
    for i in keep:
        r = references[i]
        clon, clat = float(np.mean(r["lon"])), float(np.mean(r["lat"]))
        if not K.points_in_polygons(clon, clat, polys)[0]:
            continue
        ring = [[float(x), float(y)] for x, y in zip(r["lon"], r["lat"])]
        ring.append(ring[0])
        features.append({"type": "Feature",
                         "properties": {"id": f"SKDB-{len(features) + 1:04d}", "class": r["cls"],
                                        "lat": round(clat, 6), "lon": round(clon, 6), "image": r["image"],
                                        "source": "SentinelKilnDB (CC BY-NC 4.0), Sentinel-2 Nov 2023 - Feb 2024"},
                         "geometry": {"type": "Polygon", "coordinates": [ring]}})
    return features


def parquet_rows(parquet_dir: str):
    import pyarrow.parquet as pq

    for src_split in ("train", "val", "test"):
        path = os.path.join(parquet_dir, f"{src_split}.parquet")
        if not os.path.isfile(path):
            raise SystemExit(f"missing {path}; run the download step first")
        pf = pq.ParquetFile(path)
        done = 0
        for batch in pf.iter_batches(batch_size=1024, columns=["image_name", "image", "yolo_obb_label"]):
            names = batch.column("image_name").to_pylist()
            images = batch.column("image").to_pylist()
            labels = batch.column("yolo_obb_label").to_pylist()
            for name, png, lab in zip(names, images, labels):
                yield src_split, name, png, lab
            done += len(names)
            print(f"\r{src_split}: {done:,} of {pf.metadata.num_rows:,} images", end="", file=sys.stderr)
        print(file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--parquet-dir", required=True)
    parser.add_argument("--district", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--buffer-km", type=float, default=2.0)
    args = parser.parse_args()

    polys = K.load_polygons(args.district)
    out = os.path.abspath(args.out)
    if os.path.isdir(os.path.join(out, "images")):
        raise SystemExit(f"{out}/images exists; delete {out} to prepare the dataset again")
    counts, kilns, references = convert(parquet_rows(args.parquet_dir), out, polys, args.buffer_km * 1000)
    features = dedupe_references(references, polys)
    K.write_geojson(features, os.path.join(out, "lahore_reference_sentinelkilndb.geojson"))
    with open(os.path.join(out, "dataset.yaml"), "w", encoding="utf-8") as f:
        f.write(f"# SentinelKilnDB with Lahore District held out. Written by prepare_dataset.py\n"
                f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/lahore\nnames:\n")
        for k, v in K.CLASS_NAMES.items():
            f.write(f"  {k}: {v}\n")
    summary = {"images": dict(counts), "boxes": {f"{a}/{b}": c for (a, b), c in sorted(kilns.items())},
               "lahore_reference_kilns": len(features),
               "lahore_reference_by_class": dict(Counter(f["properties"]["class"] for f in features))}
    with open(os.path.join(out, "prepare_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    print(f"\nDataset: {out}/dataset.yaml")


if __name__ == "__main__":
    main()
