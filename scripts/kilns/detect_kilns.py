#!/usr/bin/env python3
"""Find brick kilns in the district composite with the trained oriented-box model.

    detect_kilns.py --composite COMPOSITE_DIR --weights best.pt --district lahore-district.geojson --out RESULTS_DIR

The composite is cut into 128-pixel patches that overlap by 30 pixels, exactly as
SentinelKilnDB's images were cut, and each patch gets the same per-band stretch. A kiln near
a patch edge can be found in up to four patches; those copies are merged, keeping the most
confident box that isn't cut by a patch edge. Only kilns whose centre is in the district
are kept.

Writes kilns_all.geojson (every kiln at or above --conf, for the comparison step), and at or
above --report-conf: kilns.geojson, kilns.csv and kilns.kml (opens in Google Earth).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter

import numpy as np

import kilnlib as K

EDGE_PX = 2.0  # a box this close to a patch edge may be cut off
EDGE_PENALTY = 0.85


def load_composite(composite_dir: str):
    if not os.path.isfile(os.path.join(composite_dir, "grid.json")):
        raise SystemExit(f"No composite in {composite_dir}. Run step 6 (06-ubuntu-build-composite.sh) first.")
    with open(os.path.join(composite_dir, "grid.json"), encoding="utf-8") as f:
        meta = json.load(f)
    grid = K.Grid.from_dict(meta["grid"])
    rgb = np.load(os.path.join(composite_dir, "composite_rgb.npy"), mmap_mode="r")
    return rgb, grid, meta


def patch_windows(mask: np.ndarray):
    """(row, col) of the 128-pixel patches that touch the district."""
    h, w = mask.shape
    return [(y, x) for y in K.patch_origins(h) for x in K.patch_origins(w) if mask[y:y + K.PATCH, x:x + K.PATCH].any()]


def ultralytics_predictor(weights: str, imgsz: int, conf: float, iou: float, device: str):
    from ultralytics import YOLO

    model = YOLO(weights)
    names = {int(k): v for k, v in model.names.items()}

    def predict(batch_bgr):
        results = model.predict(batch_bgr, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)
        out = []
        for r in results:
            if r.obb is None or len(r.obb) == 0:
                out.append((np.zeros((0, 4, 2)), np.zeros(0, int), np.zeros(0)))
                continue
            out.append((r.obb.xyxyxyxy.cpu().numpy().reshape(-1, 4, 2),
                        r.obb.cls.cpu().numpy().astype(int), r.obb.conf.cpu().numpy()))
        return out

    return predict, names


def detect(rgb, grid: K.Grid, polys, predict, names, batch: int = 256, conf: float = 0.15, max_nodata=0.02):
    """All kilns found in the district: a list of dicts, most confident first."""
    mask = K.rasterize_polygons(polys, grid).astype(bool)
    windows = patch_windows(mask)
    print(f"{len(windows)} patches of {K.PATCH} pixels touch the district")
    raw = []  # (grid polygon px (4,2), class id, confidence, touches edge)
    skipped = 0
    t0 = time.time()
    for start in range(0, len(windows), batch):
        chunk = windows[start:start + batch]
        images, offsets = [], []
        for y, x in chunk:
            patch = np.moveaxis(np.asarray(rgb[:, y:y + K.PATCH, x:x + K.PATCH]), 0, -1)  # H, W, RGB
            if patch.shape[:2] != (K.PATCH, K.PATCH) or (patch[..., 0] == 0).mean() > max_nodata:
                skipped += 1
                continue
            norm = K.normalize_patch(patch)
            images.append(np.ascontiguousarray(norm[..., ::-1]))  # Ultralytics reads arrays as BGR
            offsets.append((y, x))
        if not images:
            continue
        for (y, x), (polys_px, cls, cf) in zip(offsets, predict(images)):
            for p, c, s in zip(polys_px, cls, cf):
                if s < conf:
                    continue
                touches = bool((p.min() < EDGE_PX) or (p.max() > K.PATCH - EDGE_PX))
                raw.append((p + np.array([x, y], dtype=np.float64), int(c), float(s), touches))
        done = min(start + batch, len(windows))
        print(f"\r  {done:,} of {len(windows):,} patches, {len(raw):,} boxes", end="", file=sys.stderr)
    print(f"\n  {time.time() - t0:.0f} s; {skipped} patches skipped for missing data", file=sys.stderr)
    if not raw:
        return [], {"patches": len(windows), "skipped": skipped, "boxes": 0}

    w, s, e, n = K.polygons_bounds(polys)
    lon_ref, lat_ref = (w + e) / 2, (s + n) / 2
    lonlat = [(grid.lon_of(p[:, 0]), grid.lat_of(p[:, 1])) for p, _, _, _ in raw]
    polys_m = np.array([np.stack(K.to_local_m(lo, la, lon_ref, lat_ref), axis=1) for lo, la in lonlat])
    ranking = [sc * (EDGE_PENALTY if t else 1.0) for _, _, sc, t in raw]
    keep, owner = K.greedy_merge(polys_m, ranking, iou_thr=0.2, contain_thr=0.6)
    copies = Counter(owner.tolist())

    kilns = []
    for i in keep:
        lo, la = lonlat[i]
        clon, clat = float(lo.mean()), float(la.mean())
        if not K.points_in_polygons(clon, clat, polys)[0]:
            continue
        length, width, bearing = K.obb_shape(polys_m[i])
        _, c, score, touches = raw[i]
        ring = [[float(a), float(b)] for a, b in zip(lo, la)]
        ring.append(ring[0])
        kilns.append({"class": names.get(c, str(c)), "confidence": round(score, 4), "lat": round(clat, 6),
                      "lon": round(clon, 6), "length_m": round(length, 1), "width_m": round(width, 1),
                      "bearing_deg": round(bearing, 1), "patches": copies[i], "cut_by_patch_edge": touches,
                      "ring": ring})
    kilns.sort(key=lambda k: -k["confidence"])
    for j, k in enumerate(kilns, start=1):
        k["id"] = f"LHR-{j:04d}"
    return kilns, {"patches": len(windows), "skipped": skipped, "boxes": len(raw)}


def to_features(kilns):
    feats = []
    for k in kilns:
        props = {key: v for key, v in k.items() if key != "ring"}
        props["google_maps"] = K.google_maps_link(k["lat"], k["lon"])
        feats.append({"type": "Feature", "properties": props,
                      "geometry": {"type": "Polygon", "coordinates": [k["ring"]]}})
    return feats


def write_outputs(kilns, stats, meta, out_dir: str, report_conf: float):
    os.makedirs(out_dir, exist_ok=True)
    feats = to_features(kilns)
    K.write_geojson(feats, os.path.join(out_dir, "kilns_all.geojson"))
    report = [f for f in feats if f["properties"]["confidence"] >= report_conf]
    K.write_geojson(report, os.path.join(out_dir, "kilns.geojson"))
    fields = ["id", "class", "confidence", "lat", "lon", "length_m", "width_m", "bearing_deg", "patches",
              "cut_by_patch_edge", "google_maps"]
    K.write_csv([f["properties"] for f in report], os.path.join(out_dir, "kilns.csv"), fields)
    days = ", ".join(meta.get("days", []))
    K.write_kml(report, os.path.join(out_dir, "kilns.kml"), f"Brick kilns, Lahore District, Sentinel-2 {days}")
    summary = {"days": meta.get("days", []), "tiles": meta.get("tiles", []), "report_conf": report_conf,
               "kilns": len(report), "by_class": dict(Counter(f["properties"]["class"] for f in report)),
               "kilns_at_or_above_conf": len(feats), **stats}
    with open(os.path.join(out_dir, "detect_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--composite", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--district", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--conf", type=float, default=0.15, help="lowest confidence kept for the comparison")
    parser.add_argument("--report-conf", type=float, default=0.40, help="confidence for the kiln list and maps")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=128)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    if not os.path.isfile(args.weights):
        raise SystemExit(f"no weights at {args.weights}; train the detector first")
    rgb, grid, meta = load_composite(args.composite)
    polys = K.load_polygons(args.district)
    predict, names = ultralytics_predictor(args.weights, args.imgsz, args.conf, args.iou, args.device)
    kilns, stats = detect(rgb, grid, polys, predict, names, batch=args.batch, conf=args.conf)
    summary = write_outputs(kilns, stats, meta, args.out, args.report_conf)
    print(json.dumps(summary, indent=1))
    print(f"\nKiln list: {args.out}/kilns.csv   Google Earth: {args.out}/kilns.kml")


if __name__ == "__main__":
    main()
