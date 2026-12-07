#!/usr/bin/env python3
"""Build the district's red-green-blue composite on SentinelKilnDB's grid.

    build_composite.py --scenes SCENES_DIR --district lahore-district.geojson --out COMPOSITE_DIR

The model learned from images Google Earth Engine made at 10 m per pixel in latitude and
longitude, from a median of several passes. This script does the same with the downloaded
tiles: each pixel of a longitude-latitude grid around the district takes the nearest 10 m
pixel of its UTM tile, and the composite is the per-pixel median of the days, which removes
haze or smoke seen on only one day. Values stay raw 16-bit reflectance numbers; the detector
stretches each 128-pixel patch itself, as SentinelKilnDB did.

Writes composite_rgb.npy (3 x H x W, uint16, red green blue), grid.json, a stretched
composite_visual.jpg with a world file for QGIS or ArcGIS, and composite_preview.jpg.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

import kilnlib as K

BAND_ORDER = ("B04", "B03", "B02")  # red, green, blue


def sampling_plan(grid: K.Grid, tiles: dict, rows_per_chunk: int = 256):
    """For each tile, the grid pixels it fills (first tile wins) and the source pixel of each."""
    order = sorted(tiles, key=lambda t: (tiles[t]["zone"], t))
    filled = np.zeros(grid.height * grid.width, dtype=bool)
    plan = {t: {"mask": np.zeros(grid.height * grid.width, dtype=bool), "src": []} for t in order}
    cols = np.arange(grid.width)
    lon_row = grid.lon_of(cols + 0.5)
    for r0 in range(0, grid.height, rows_per_chunk):
        r1 = min(grid.height, r0 + rows_per_chunk)
        lat = grid.lat_of(np.arange(r0, r1) + 0.5)[:, None]
        lon = np.broadcast_to(lon_row[None, :], (r1 - r0, grid.width))
        lat = np.broadcast_to(lat, (r1 - r0, grid.width))
        flat0 = r0 * grid.width
        for t in order:
            g = tiles[t]
            east, north = K.utm_forward(lat, lon, g["zone"])
            c = np.floor((east - g["ulx"]) / 10.0).astype(np.int64)
            r = np.floor((g["uly"] - north) / 10.0).astype(np.int64)
            ok = (c >= 0) & (c < g["ncols"]) & (r >= 0) & (r < g["nrows"])
            ok = ok.ravel()
            idx = np.nonzero(ok & ~filled[flat0:flat0 + ok.size])[0]
            if idx.size:
                plan[t]["mask"][flat0 + idx] = True
                plan[t]["src"].append((r.ravel()[idx] * g["ncols"] + c.ravel()[idx]).astype(np.int32))
                filled[flat0 + idx] = True
    for t in order:
        plan[t]["src"] = np.concatenate(plan[t]["src"]) if plan[t]["src"] else np.zeros(0, dtype=np.int32)
    return plan, filled


def median_ignoring_zeros(stack: np.ndarray) -> np.ndarray:
    """Per-pixel median over the first axis of a uint16 stack, leaving out zeros (no data)."""
    valid = (stack > 0).sum(axis=0)
    s = np.where(stack == 0, np.uint32(1 << 20), stack.astype(np.uint32))
    s.sort(axis=0)
    lo = np.maximum((valid - 1) // 2, 0)[None]
    hi = np.minimum(valid // 2, stack.shape[0] - 1)[None]
    med = (np.take_along_axis(s, lo, 0)[0] + np.take_along_axis(s, hi, 0)[0] + 1) // 2
    med[valid == 0] = 0
    return med.astype(np.uint16)


def stretch_to_8bit(rgb: np.ndarray, sample_mask: np.ndarray, lo_pct=2.0, hi_pct=98.0):
    """A fixed percentile stretch of the whole composite, for pictures (not for the detector)."""
    out = np.zeros(rgb.shape[1:] + (3,), dtype=np.uint8)
    step = max(1, int(np.sqrt(sample_mask.size / 2e6)))
    sm = sample_mask[::step, ::step]
    for b in range(3):
        band = rgb[b]
        vals = band[::step, ::step][sm & (band[::step, ::step] > 0)]
        if vals.size == 0:
            continue
        lo, hi = np.percentile(vals, [lo_pct, hi_pct])
        for r0 in range(0, band.shape[0], 512):
            chunk = band[r0:r0 + 512].astype(np.float32)
            out[r0:r0 + 512, :, b] = (np.clip((chunk - lo) / max(hi - lo, 1.0), 0, 1) * 255).astype(np.uint8)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scenes", required=True)
    parser.add_argument("--district", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--margin-deg", type=float, default=0.012)
    args = parser.parse_args()
    t_start = time.time()

    if not os.path.isdir(args.scenes) or not any(n.endswith(".SAFE") for n in os.listdir(args.scenes)):
        raise SystemExit(f"No Sentinel-2 scenes in {args.scenes}. Run step 2 (02-ubuntu-download-scenes.sh) first.")
    products = []
    for name in sorted(os.listdir(args.scenes)):
        path = os.path.join(args.scenes, name)
        if os.path.isdir(path) and name.endswith(".SAFE"):
            try:
                info = K.safe_info(path)
            except ValueError as err:
                print(f"skip {name}: {err}", file=sys.stderr)
                continue
            info["geo"] = K.tile_geocoding(info["mtd_tl"])
            products.append(info)
    if not products:
        raise SystemExit(f"no complete L2A products in {args.scenes}; run the download step first")
    by_day = defaultdict(dict)
    tiles = {}
    for p in products:
        by_day[p["day"]][p["tile"]] = p
        tiles.setdefault(p["tile"], p["geo"])
    days = sorted(by_day)
    print(f"{len(products)} products: tiles {', '.join(sorted(tiles))}; days {', '.join(days)}")

    polys = K.load_polygons(args.district)
    grid = K.Grid.around(*K.polygons_bounds(polys), margin_deg=args.margin_deg)
    mask = K.rasterize_polygons(polys, grid).astype(bool)
    print(f"grid {grid.width} x {grid.height} pixels of {grid.res:.8f} degrees")

    plan, filled = sampling_plan(grid, tiles)
    covered = filled.reshape(grid.height, grid.width)[mask].mean()
    print(f"the tiles cover {covered * 100:.2f}% of the district")
    if covered < 0.999:
        print("!! some of the district is outside every tile; add the missing tile to TILES", file=sys.stderr)

    os.makedirs(args.out, exist_ok=True)
    tmp = os.path.join(args.out, "days")
    os.makedirs(tmp, exist_ok=True)
    day_arrays = []
    for day in days:
        path = os.path.join(tmp, f"{day}.npy")
        arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint16, shape=(3, grid.height, grid.width))
        for b, band in enumerate(BAND_ORDER):
            flat = arr[b].reshape(-1)
            for tile, p in sorted(by_day[day].items()):
                if not plan[tile]["mask"].any():
                    continue
                t0 = time.time()
                data = K.read_jp2(p["bands"][band])
                g = p["geo"]
                if data.shape != (g["nrows"], g["ncols"]):
                    raise SystemExit(f"{p['bands'][band]}: shape {data.shape}, metadata says {g['nrows']} x {g['ncols']}")
                flat[plan[tile]["mask"]] = data.ravel()[plan[tile]["src"]]
                del data
                print(f"  {day} {tile} {band}: {time.time() - t0:.0f} s", flush=True)
        arr.flush()
        valid = (arr[0] > 0)[mask].mean()
        print(f"{day}: {valid * 100:.1f}% of the district has data")
        day_arrays.append(arr)

    comp = np.lib.format.open_memmap(os.path.join(args.out, "composite_rgb.npy"), mode="w+",
                                     dtype=np.uint16, shape=(3, grid.height, grid.width))
    for b in range(3):
        for r0 in range(0, grid.height, 256):
            comp[b, r0:r0 + 256] = median_ignoring_zeros(np.stack([a[b, r0:r0 + 256] for a in day_arrays]))
    comp.flush()
    valid = (comp[0] > 0)[mask].mean()
    print(f"composite: {valid * 100:.2f}% of the district has data")

    meta = {"grid": grid.to_dict(), "days": days, "tiles": sorted(tiles), "bands": list(BAND_ORDER),
            "products": [p["name"] for p in products], "district_coverage": round(float(valid), 5)}
    with open(os.path.join(args.out, "grid.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)

    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    visual = stretch_to_8bit(comp, mask)
    img = Image.fromarray(visual)
    img.save(os.path.join(args.out, "composite_visual.jpg"), quality=90)
    K.write_world_file(os.path.join(args.out, "composite_visual.jpg"), grid)
    scale = max(1, int(np.ceil(grid.width / 2400)))
    small = img.resize((grid.width // scale, grid.height // scale), Image.BILINEAR)
    small.save(os.path.join(args.out, "composite_preview.jpg"), quality=88)
    with open(os.path.join(args.out, "composite_preview.json"), "w", encoding="utf-8") as f:
        w, s, e, n = grid.bounds()
        json.dump({"bounds": [w, s, e, n], "width": small.width, "height": small.height}, f)
    for a in day_arrays:
        del a
    print(f"done in {(time.time() - t_start) / 60:.1f} min: {args.out}/composite_rgb.npy")


if __name__ == "__main__":
    main()
