#!/usr/bin/env python3
"""Collect a run's results into the GitHub repository folder, with the updated kiln list.

    publish_results.py --repo REPO_DIR --work WORK_DIR --district lahore-district.geojson
                       --checked checked_detections.csv [--conf 0.40] [--radius-m 100]

--checked holds the check by eye: one row per detection that is not in the IGP list, with the
verdict "kiln" or "not a kiln". The kilns join the IGP list's kilns in the district to make the
updated list; the others are counted as false detections. Writes into the repository:
  results/lahore-kilns-updated.csv, .geojson, .kml   the IGP list's kilns in the district plus the additions
  results/additional-kilns.csv, .geojson, .kml       the additions, with their outlines
  results/additional-kilns-igp-format.csv            the additions in the IGP file's own columns
  results/not-kilns.csv, .geojson, .kml              the detections the check found are not kilns
  results/summary.json                               every number in the README
It also copies the small outputs of steps 4-9 into results/ and the trained model into model/,
draws the README's figures into images/ and writes the results into README.md between the
results markers. Files over 50 MB are never copied.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import glob
import json
import math
import os
import shutil
import subprocess
import sys
from collections import Counter

import numpy as np

import kilnlib as K
import export_kml as X
from compare_and_map import load_detections, match

MAX_MB = 50
START, END = "<!-- results:start -->", "<!-- results:end -->"
ADD_PREFIX = "SPX-LHR-"
IGP_SOURCE = "IGP list (Hamdani et al. 2025)"
ADD_SOURCE = "Added by Spatialox: model detection checked by eye"
CLOSE_M = 40          # IGP points closer than this are closer than one kiln is wide
NEAR_M = 300          # how far to look for a detection near an IGP kiln the model missed
GALLERY_NOT_KILNS = 8

# The same colour means the same thing in every figure and Google Earth file.
ON_IMAGE = {"found": "#3cd25a", "missed": "#eb3c3c", "added": "#ffd60a", "not": "#9887ef"}
ON_WHITE = {"igp": "#008a17", "added": "#f2a600", "not": "#6a4ce2"}
INK, INK2, GRID_INK = "#191919", "#666666", "#e7e7e7"
CREDIT = ("Contains modified Copernicus Sentinel data 2026 · IGP list: Hamdani et al. 2025 (CC BY 4.0) · "
          "Outline: OpenStreetMap contributors · Analysis: Spatialox, spatialox.com")

KILN_WORDS = {"kiln", "brick kiln", "yes", "y", "true", "real", "real kiln"}
NOT_WORDS = {"not a kiln", "not kiln", "no kiln", "no", "n", "false", "false detection", "not"}

REASONS = {
    "taken": "a detection of confidence {conf} or more is within {r} m, but it was matched to another IGP kiln",
    "weak": "the only detections within {r} m have confidence under {conf}",
    "near": "the nearest detection is {r}-{near} m away",
    "none": "no detection of any confidence within {near} m",
}

# (source under the work folder, destination under the repository); a trailing / keeps the file name
COPIES = [
    ("results/kilns.csv", "results/detections/kilns.csv"),
    ("results/kilns.geojson", "results/detections/kilns.geojson"),
    ("results/kilns.kml", "results/detections/kilns.kml"),
    ("results/kilns_all.geojson", "results/detections/kilns_all.geojson"),
    ("results/detect_summary.json", "results/detections/detect_summary.json"),
    ("results/comparison.md", "results/comparison/comparison.md"),
    ("results/comparison.json", "results/comparison/comparison.json"),
    ("results/detections_compared.csv", "results/comparison/detections_compared.csv"),
    ("results/references_not_found.csv", "results/comparison/references_not_found.csv"),
    ("results/kilns_vs_igp.kml", "results/google-earth/kilns_vs_igp.kml"),
    ("results/igp_kilns.kml", "results/google-earth/igp_kilns.kml"),
    ("results/igp_not_detected.kml", "results/google-earth/igp_not_detected.kml"),
    ("results/detected_kilns.kml", "results/google-earth/detected_kilns.kml"),
    ("results/kml_summary.json", "results/google-earth/kml_summary.json"),
    ("results/kilns_map.png", "results/maps/kilns_map.png"),
    ("results/kilns_map.html", "results/maps/kilns_map.html"),
    ("results/composite_preview.jpg", "results/maps/composite_preview.jpg"),
    ("composite/composite_visual.jpg", "results/composite/composite_visual.jpg"),
    ("composite/composite_visual.jgw", "results/composite/composite_visual.jgw"),
    ("composite/composite_visual.prj", "results/composite/composite_visual.prj"),
    ("composite/grid.json", "results/composite/grid.json"),
    ("dataset/prepare_summary.json", "results/training/prepare_summary.json"),
    ("runs/kilns/results.csv", "results/training/results.csv"),
    ("runs/kilns/args.yaml", "results/training/args.yaml"),
    ("runs/kilns/*.png", "results/training/"),
    ("runs/kilns/labels.jpg", "results/training/labels.jpg"),
    ("runs/kilns/val_batch0_*.jpg", "results/training/"),
    ("runs/lahore-test/*.png", "results/training/lahore-test/"),
    ("runs/lahore-test/val_batch0_*.jpg", "results/training/lahore-test/"),
    ("runs/kilns/weights/best.pt", "model/lahore-kilns-yolo11s-obb.pt"),
]


# ------------------------------------------------------------------------------------- reading


def copy_outputs(work, repo):
    copied, skipped = [], []
    for src, dst in COPIES:
        paths = sorted(glob.glob(os.path.join(work, src))) if "*" in src else [os.path.join(work, src)]
        if not paths:
            skipped.append(f"{src} (not found)")
        for p in paths:
            if not os.path.isfile(p):
                skipped.append(f"{src} (not found)")
                continue
            mb = os.path.getsize(p) / 1e6
            if mb > MAX_MB:
                skipped.append(f"{os.path.relpath(p, work)} ({mb:.0f} MB, too big)")
                continue
            target = os.path.join(repo, dst, os.path.basename(p)) if dst.endswith("/") else os.path.join(repo, dst)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copyfile(p, target)
            copied.append(os.path.relpath(target, repo))
    return copied, skipped


def read_checked(path):
    """{detection id: "kiln" or "not a kiln"} from the check-by-eye file, and notes on rows it skipped."""
    verdicts, notes = {}, []
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.reader(f) if r and not r[0].lstrip().startswith("#")]
    if not rows:
        return verdicts, notes
    head = [h.strip().lower() for h in rows[0]]
    if "detection_id" not in head or "verdict" not in head:
        raise SystemExit(f"{path}: the first row must name the columns detection_id and verdict")
    i_id, i_v = head.index("detection_id"), head.index("verdict")
    for r in rows[1:]:
        if len(r) <= max(i_id, i_v) or not r[i_id].strip():
            continue
        det, word = r[i_id].strip(), r[i_v].strip().lower()
        if word in KILN_WORDS:
            verdicts[det] = "kiln"
        elif word in NOT_WORDS:
            verdicts[det] = "not a kiln"
        else:
            notes.append(f"{det}: verdict '{r[i_v]}' is neither 'kiln' nor 'not a kiln', so it counts as not checked")
    return verdicts, notes


def skdb_matches(path):
    """{detection id: SentinelKilnDB kiln id or ""} from step 8's detections_compared.csv."""
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["id"]: (r.get("skdb_match") or "").strip() for r in csv.DictReader(f)}


def igp_vocabulary(csv_path, polys):
    """The IGP file's columns, its own word for each kiln type, and its state name in the district."""
    import pandas as pd

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    cols = {c.lower().strip(): c for c in df.columns}
    lat = next(cols[c] for c in ("lat", "latitude", "y") if c in cols)
    lon = next(cols[c] for c in ("lon", "long", "longitude", "x") if c in cols)
    typ = next((cols[c] for c in ("type", "class", "kiln_type") if c in cols), None)
    state = next((cols[c] for c in ("state", "province") if c in cols), None)
    words = {}
    if typ:
        for raw in df[typ].dropna().astype(str).unique():
            words.setdefault(K.kiln_type(raw), raw)
    inside = K.points_in_polygons(df[lon].to_numpy(float), df[lat].to_numpy(float), polys)
    state_word = None
    if state and inside.any():
        state_word = Counter(df.loc[inside, state].dropna().astype(str)).most_common(1)[0][0]
    colmap = {"lat": lat, "lon": lon, "type": typ, "state": state,
              "id": next((cols[c] for c in ("id", "fid", "kiln_id") if c in cols), None)}
    return list(df.columns), colmap, words, state_word


# ------------------------------------------------------------------------------------- analysis


def distances(lat, lon, pts):
    if not pts:
        return np.zeros(0)
    return K.haversine_m(lat, lon, np.array([p["lat"] for p in pts]), np.array([p["lon"] for p in pts]))


def miss_reason(r, dets_all, conf, radius):
    """Why the model missed an IGP kiln, and the detection nearest to it as (index, metres) or None."""
    d = distances(r["lat"], r["lon"], dets_all)
    if d.size == 0:
        return "none", None
    within = [i for i in np.argsort(d) if d[i] <= radius]
    strong = [i for i in within if dets_all[i]["confidence"] >= conf]
    if strong:
        return "taken", (int(strong[0]), float(d[strong[0]]))
    if within:
        return "weak", (int(within[0]), float(d[within[0]]))
    j = int(np.argmin(d))
    return ("near" if d[j] <= NEAR_M else "none"), (j, float(d[j]))


def close_pairs(igp, found_set, max_m=CLOSE_M):
    out = []
    for a in range(len(igp)):
        d = distances(igp[a]["lat"], igp[a]["lon"], igp[a + 1:])
        for k in np.nonzero(d < max_m)[0]:
            b = a + 1 + int(k)
            out.append({"ids": [igp[a]["id"], igp[b]["id"]], "metres": round(float(d[k])),
                        "found_by_model": [a in found_set, b in found_set]})
    return sorted(out, key=lambda p: p["metres"])


def by_threshold(dets, kiln_ids, not_ids, conf, total_kilns):
    rows, t = [], conf
    while True:
        sel = [d for d in dets if d["confidence"] >= t - 1e-9]
        if not sel:
            break
        k = sum(d["id"] in kiln_ids for d in sel)
        w = sum(d["id"] in not_ids for d in sel)
        u = len(sel) - k - w
        rows.append({"conf": round(t, 2), "detections": len(sel), "kilns": k, "not_kilns": w, "not_checked": u,
                     "share_kilns": None if u else round(k / len(sel), 3),
                     "share_of_updated_list_found": round(k / total_kilns, 3) if total_kilns else None})
        t = round(t + 0.05, 2)
    return rows


# ------------------------------------------------------------------------------------- figures


def font(size, bold=False):
    """DejaVu Sans, which matplotlib carries with it, so no system font is needed."""
    from PIL import ImageFont

    try:
        from matplotlib import font_manager

        path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans",
                                                                 weight="bold" if bold else "normal"))
        return ImageFont.truetype(path, size)
    except Exception:  # noqa: BLE001 - any font is better than none
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()


def load_grid(composite_dir):
    with open(os.path.join(composite_dir, "grid.json"), encoding="utf-8") as f:
        return K.Grid.from_dict(json.load(f)["grid"])


def composite_crops(composite_dir):
    """A function giving the composite's pixels around a point, or None without composite_visual.jpg.

    crop(lon, lat, half) -> (RGB window covering grid columns x0..x0+2*half and rows y0..y0+2*half, x0, y0)
    """
    from PIL import Image

    path = os.path.join(composite_dir, "composite_visual.jpg")
    if not os.path.isfile(path):
        return None
    Image.MAX_IMAGE_PIXELS = None
    grid = load_grid(composite_dir)
    visual = np.asarray(Image.open(path).convert("RGB"))

    def crop(lon, lat, half):
        cx, cy = int(grid.x_of(lon)), int(grid.y_of(lat))
        x0, y0 = cx - half, cy - half
        win = np.zeros((2 * half, 2 * half, 3), np.uint8)
        ys0, xs0 = max(0, y0), max(0, x0)
        ys1, xs1 = min(visual.shape[0], y0 + 2 * half), min(visual.shape[1], x0 + 2 * half)
        if ys1 > ys0 and xs1 > xs0:
            win[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0] = visual[ys0:ys1, xs0:xs1]
        return win, x0, y0

    return crop


def draw_gallery(path, items, crop, grid, title, subtitle, colour, half=25, tile=300, cols=4):
    """Tiles of the imagery around each item, its outline drawn on top, and up to three caption lines."""
    from PIL import Image, ImageDraw

    rgb = tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))
    cols = min(cols, max(1, len(items)))
    rows = math.ceil(len(items) / cols)
    pad, cap, top, foot = 18, 74, 92, 34
    width = max(cols * tile + (cols + 1) * pad, int(font(24, bold=True).getlength(title)) + 2 * pad,
                int(font(16).getlength(subtitle)) + 2 * pad, 560)
    height = top + rows * (tile + cap) + (rows - 1) * pad // 2 + foot
    canvas = Image.new("RGB", (width, height), (11, 18, 38))
    d = ImageDraw.Draw(canvas)
    d.text((pad, 18), title, fill=(240, 244, 250), font=font(24, bold=True))
    d.text((pad, 54), subtitle, fill=(170, 182, 204), font=font(16))
    zoom = tile / (2 * half)
    for k, item in enumerate(items):
        r, c = divmod(k, cols)
        x = pad + c * (tile + pad)
        y = top + r * (tile + cap + pad // 2)
        win, x0, y0 = crop(item["lon"], item["lat"], half)
        im = Image.fromarray(np.ascontiguousarray(win)).resize((tile, tile), Image.NEAREST)
        dd = ImageDraw.Draw(im)
        pts = [((float(grid.x_of(px)) - x0) * zoom, (float(grid.y_of(py)) - y0) * zoom) for px, py in item["ring"]]
        dd.line(pts + [pts[0]], fill=(0, 0, 0), width=5)
        dd.line(pts + [pts[0]], fill=rgb, width=3)
        bar = 100 * zoom / 10      # 100 m at 10 m a pixel
        dd.rectangle([10, tile - 18, 10 + bar, tile - 12], fill=(255, 255, 255), outline=(0, 0, 0))
        dd.text((14 + bar, tile - 24), "100 m", fill=(255, 255, 255), font=font(13), stroke_width=2,
                stroke_fill=(0, 0, 0))
        canvas.paste(im, (x, y))
        for line, (text, size, shade) in enumerate(zip(item["caption"], (17, 14, 14),
                                                       (rgb, (214, 222, 236), (150, 162, 186)))):
            d.text((x, y + tile + 6 + line * 22), text, fill=shade, font=font(size, bold=line == 0))
    d.text((pad, height - foot + 8), "Contains modified Copernicus Sentinel data 2026 · Spatialox, spatialox.com",
           fill=(130, 142, 166), font=font(13))
    canvas.save(path, optimize=True)


def gallery_of_additions(path, add_rows, crop, grid):
    items = [{"lon": a["lon"], "lat": a["lat"], "ring": a["ring"],
              "caption": [f"{k}. {a['kiln_id']}", f"{a['detection_id']} · {a['type']} {a['confidence']:.2f}"
                          + (" · in SentinelKilnDB" if a["sentinelkilndb_id"] else ""),
                          f"{a['lat']:.5f}, {a['lon']:.5f}"]}
             for k, a in enumerate(add_rows, start=1)]
    draw_gallery(path, items, crop, grid, f"The {kilns(len(add_rows))} missing from the IGP list",
                 "Sentinel-2 at 10 m, 500 m across, numbered as on the map; the yellow box is the model's",
                 ON_IMAGE["added"])


def gallery_of_not_kilns(path, not_kilns, crop, grid):
    top = sorted(not_kilns, key=lambda d: -d["confidence"])[:GALLERY_NOT_KILNS]
    items = [{"lon": d["lon"], "lat": d["lat"], "ring": d["ring"],
              "caption": [d["id"], f"model: {d['class']} {d['confidence']:.2f}", f"{d['lat']:.5f}, {d['lon']:.5f}"]}
             for d in top]
    what = "the detection" if len(top) == 1 else f"the {len(top)} detections"
    draw_gallery(path, items, crop, grid, f"Not kilns: {what} the model was surest about",
                 "Sentinel-2 at 10 m, 500 m across; the violet box is the model's", ON_IMAGE["not"])


def draw_map(path, composite_dir, polys, igp, found, missed, adds, not_kilns, days):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects as pe
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    grid = load_grid(composite_dir)
    img = Image.open(os.path.join(composite_dir, "composite_preview.jpg"))
    w, s, e, n = grid.bounds()
    lat_mid = (s + n) / 2
    fig, ax = plt.subplots(figsize=(11, 10.4), dpi=140)
    ax.imshow(np.asarray(img), extent=[w, e, s, n], aspect=1 / math.cos(math.radians(lat_mid)))
    for poly in polys:
        ring = np.asarray(poly[0])
        ax.plot(ring[:, 0], ring[:, 1], color="white", lw=1.4)
    if not_kilns:
        p = np.array([(d["lon"], d["lat"]) for d in not_kilns])
        ax.scatter(p[:, 0], p[:, 1], s=34, marker="X", c=ON_IMAGE["not"], edgecolors="black", linewidths=0.5,
                   label=f"Detection, not a kiln (checked by eye): {len(not_kilns)}", zorder=3)
    if found:
        p = np.array([(igp[j]["lon"], igp[j]["lat"]) for j in found])
        ax.scatter(p[:, 0], p[:, 1], s=16, c=ON_IMAGE["found"], edgecolors="black", linewidths=0.4,
                   label=f"IGP kiln, found by the model: {len(found)}", zorder=4)
    if missed:
        p = np.array([(igp[j]["lon"], igp[j]["lat"]) for j in missed])
        ax.scatter(p[:, 0], p[:, 1], s=30, facecolors="none", edgecolors=ON_IMAGE["missed"], linewidths=1.6,
                   label=f"IGP kiln, not found by the model: {len(missed)}", zorder=4)
    if adds:
        p = np.array([(a["lon"], a["lat"]) for a in adds])
        ax.scatter(p[:, 0], p[:, 1], s=190, marker="*", c=ON_IMAGE["added"], edgecolors="black", linewidths=0.7,
                   label=f"Kiln missing from the IGP list, added: {len(adds)}", zorder=6)
        for k, a in enumerate(adds, start=1):
            ax.annotate(str(k), (a["lon"], a["lat"]), xytext=(6, 4), textcoords="offset points",
                        color=ON_IMAGE["added"], fontsize=10, fontweight="bold", zorder=7,
                        path_effects=[pe.withStroke(linewidth=2.6, foreground="black")])
    # 10 km scale bar
    km = 10 / (111.32 * math.cos(math.radians(lat_mid)))
    x0, y0 = w + 0.03 * (e - w), s + 0.035 * (n - s)
    ax.plot([x0, x0 + km], [y0, y0], color="white", lw=4, solid_capstyle="butt", zorder=8,
            path_effects=[pe.withStroke(linewidth=6, foreground="black")])
    ax.text(x0 + km / 2, y0 + 0.012 * (n - s), "10 km", color="white", ha="center", fontsize=10, zorder=8,
            path_effects=[pe.withStroke(linewidth=2.4, foreground="black")])
    ax.set_xlim(w, e)
    ax.set_ylim(s, n)
    ax.set_title(f"Brick kilns in Lahore District: the IGP list, the model's detections and the check by eye\n"
                 f"Sentinel-2 composite of {nice_days(days)}", fontsize=13, color=INK)
    ax.legend(loc="upper left", fontsize=9.5, framealpha=0.94)
    ax.set_xlabel("Longitude", color=INK2)
    ax.set_ylabel("Latitude", color=INK2)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.text(0.5, 0.008, CREDIT, ha="center", fontsize=7.5, color=INK2)
    fig.savefig(path, dpi=140, pil_kwargs={"quality": 88})
    plt.close(fig)


def draw_confidence(path, dets, igp_ids, add_ids, not_ids, conf):
    """Stacked bars: the detections in each confidence band, by what the check found."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = max(d["confidence"] for d in dets)
    edges = [round(conf + 0.05 * k, 2) for k in range(int(math.ceil((top - conf) / 0.05 + 1e-9)) + 1)]
    if len(edges) < 2:
        edges = [conf, conf + 0.05]
    groups = [("igp", "In the IGP list", igp_ids), ("added", "Kiln missing from the list (added)", add_ids),
              ("not", "Not a kiln", not_ids)]
    counts = {g: [] for g, _, _ in groups}
    for lo, hi in zip(edges[:-1], edges[1:]):
        band = [d["id"] for d in dets if lo - 1e-9 <= d["confidence"] < hi - 1e-9 or (hi == edges[-1] and d["confidence"] >= hi)]
        for g, _, ids in groups:
            counts[g].append(sum(i in ids for i in band))
    x = np.arange(len(edges) - 1)
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    bottom = np.zeros(len(x))
    for g, label, _ in groups:
        v = np.array(counts[g])
        ax.bar(x, v, 0.72, bottom=bottom, color=ON_WHITE[g], edgecolor="white", linewidth=2, label=label, zorder=3)
        bottom += v
    for i in x:
        total = bottom[i]
        if total:
            kilns = counts["igp"][i] + counts["added"][i]
            ax.text(i, total + max(bottom) * 0.015, f"{kilns / total:.0%} kilns", ha="center", va="bottom",
                    fontsize=9.5, color=INK2)
    ax.set_xticks(x, [f"{lo:.2f}–{hi:.2f}" for lo, hi in zip(edges[:-1], edges[1:])], fontsize=9.5, color=INK2)
    ax.set_xlabel("Model confidence", color=INK2, fontsize=10)
    ax.set_ylabel("Detections", color=INK2, fontsize=10)
    ax.tick_params(axis="y", colors=INK2, labelsize=9.5, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID_INK, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.set_ylim(0, max(bottom) * 1.12)
    fig.text(0.012, 0.975, "Most false detections have low confidence, but not all", fontsize=14,
             color=INK, fontweight="bold", ha="left", va="top")
    fig.text(0.012, 0.915, f"The model's {len(dets)} detections at confidence {conf:.2f} or more, by what the "
             "comparison with the IGP list and the check by eye found", fontsize=10.5, color=INK2, ha="left", va="top")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3, fontsize=9.5, frameon=False, labelcolor=INK,
              handlelength=1.2, columnspacing=1.6, borderaxespad=0)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------------- README


def pct(a, b):
    return f"{a / b:.0%}" if b else "n/a"


def kilns(n):
    return f"{n} kiln" if n == 1 else f"{n} kilns"


def nice_days(days):
    out = []
    for d in days:
        try:
            out.append(datetime.date.fromisoformat(d))
        except ValueError:
            return ", ".join(days)
    if not out:
        return ""
    parts = [f"{x.day} {x.strftime('%b')}" for x in out]
    joined = ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]
    return f"{joined} {out[-1].year}"


def results_block(s, images):
    conf, rad = f"{s['conf']:.2f}", f"{s['radius_m']:.0f}"
    n, x, y, d = s["igp_in_district"], s["igp_found"], s["igp_not_found"], s["detections"]
    adds, nots, unchecked = s["additions"], s["not_kilns"], s["detections_not_checked"]
    good = s["detections_in_igp"] + s["additions_at_conf"]
    L = [START, "## Results", ""]

    # ---- in short
    L.append("**In short**")
    L.append("")
    L.append(f"- The model found **{x} of the {n} kilns** the IGP list has in Lahore District ({pct(x, n)}), on a "
             f"Sentinel-2 composite of {nice_days(s['days'])}.")
    if adds:
        sk = s["additions_in_sentinelkilndb"]
        line = (f"- It also found **{kilns(len(adds))} that {'is' if len(adds) == 1 else 'are'} not in the IGP list**. "
                f"Spatialox checked every detection outside the list by eye in Google Earth Pro, and the updated "
                f"list adds {'this kiln' if len(adds) == 1 else f'these {len(adds)}'}: **{s['updated_list']} kilns**.")
        if s["skdb_available"]:
            line += (f" {sk} of the {len(adds)} {'is' if sk == 1 else 'are'} also in SentinelKilnDB's 2023-24 labels."
                     if sk else " None of them is in SentinelKilnDB's 2023-24 labels either.")
        L.append(line)
    if not unchecked and d:
        line = (f"- **{len(nots)} of the {d} detections {'is not a kiln' if len(nots) == 1 else 'are not kilns'}**, "
                f"so {pct(good, d)} of the detections are kilns.")
        if s["skdb_available"] and nots and s["not_kilns_in_sentinelkilndb"] == 0:
            line += (" Every detection that matched a published list (the IGP list or SentinelKilnDB) was a kiln; "
                     f"all {len(nots)} mistakes were in neither list.")
        L.append(line)
    elif unchecked:
        L.append(f"- {len(unchecked)} detections outside the IGP list have not been checked by eye yet.")
    tz = s["type_by_igp_class"].get("Zigzag")
    if tz and tz["matched"]:
        wrong = tz["matched"] - tz["same"]
        L.append(f"- The kiln type is the weak point: of the {tz['matched']} IGP zigzag kilns it found, the model called "
                 f"{wrong} FCBK. Use the model to find kilns, not to tell their type.")
    L.append("")

    # ---- table
    L += ["| | Kilns |", "|---|---:|",
          f"| IGP list, inside Lahore District | **{n}** |",
          f"| ... found by the model | {x} ({pct(x, n)}) |",
          f"| ... not found | {y} |",
          f"| Model detections (confidence {conf} or more) | {d} |",
          f"| ... in the IGP list (centres within {rad} m) | {s['detections_in_igp']} |",
          f"| ... not in the IGP list, checked by eye: **brick kilns, added** | **{s['additions_at_conf']}** |",
          f"| ... not in the IGP list, checked by eye: not kilns | {len(nots)} |"]
    if unchecked:
        L.append(f"| ... not in the IGP list, not checked yet | {len(unchecked)} |")
    L += [f"| **Updated kiln list: the IGP list plus the additions** | **{s['updated_list']}** |", ""]
    if "map" in images:
        L += [f"![Lahore District: the IGP list's kilns found and missed by the model, the kilns added, and the "
              f"detections that are not kilns]({images['map']})", ""]
        L += ["Green dots: IGP kilns the model found. Red rings: IGP kilns it missed. Yellow stars: kilns missing "
              "from the IGP list, numbered as in the table below. Violet crosses: detections that are not kilns. "
              "To look at any of them up close, open "
              "[results/lahore-kilns-updated.kml](results/lahore-kilns-updated.kml) and "
              "[results/not-kilns.kml](results/not-kilns.kml) in Google Earth Pro.", ""]

    # ---- additions
    if adds:
        L += [f"### The {kilns(len(adds))} missing from the IGP list", "",
              "[results/additional-kilns.csv](results/additional-kilns.csv) lists them (also as .geojson and .kml), "
              "and [results/additional-kilns-igp-format.csv](results/additional-kilns-igp-format.csv) has them in the "
              "IGP file's own columns, ready to add to it.", ""]
        if "additions" in images:
            L += [f"![The kilns missing from the IGP list on Sentinel-2]({images['additions']})", ""]
        head = "| # | Kiln | Detection | Type (model) | Confidence |"
        rule = "|---:|---|---|---|---:|"
        if s["skdb_available"]:
            head += " In SentinelKilnDB |"
            rule += "---|"
        L += [head + " Latitude | Longitude | Look |", rule + "---:|---:|---|"]
        for k, a in enumerate(adds, start=1):
            row = f"| {k} | {a['kiln_id']} | {a['detection_id']} | {a['type']} | {a['confidence']:.2f} |"
            if s["skdb_available"]:
                row += f" {'yes' if a['sentinelkilndb_id'] else 'no'} |"
            L.append(row + f" {a['lat']:.5f} | {a['lon']:.5f} | [Google Maps]({a['google_maps']}) |")
        L.append("")

    # ---- not kilns
    if nots:
        text = (f"{len(nots)} detections are not kilns. They are in [results/not-kilns.csv](results/not-kilns.csv) "
                "(also .geojson and .kml), and are worth adding as background examples when the model is trained "
                "again.")
        if "not_kilns" in images:
            text += f" Here are the {min(GALLERY_NOT_KILNS, len(nots))} the model was surest about:"
        L += ["### What the model mistook for kilns", "", text, ""]
        if "not_kilns" in images:
            L += [f"![Detections that the check by eye found are not kilns]({images['not_kilns']})", ""]

    # ---- confidence
    rows = s["by_threshold"]
    if rows:
        L += ["### Choosing the confidence cut-off", ""]
        if "confidence" in images:
            L += [f"![Detections by confidence: kilns in the IGP list, kilns added, and not kilns]({images['confidence']})",
                  ""]
        L += ["| Confidence | Detections | Kilns | Not kilns | Share that are kilns | Kilns found, of the "
              f"{s['updated_list']} |", "|---:|---:|---:|---:|---:|---:|"]
        for r in [r for r in rows if r["detections"] >= 10]:
            share = "n/a" if r["share_kilns"] is None else f"{r['share_kilns']:.0%}"
            found_share = "" if r["share_of_updated_list_found"] is None else f"{r['share_of_updated_list_found']:.0%}"
            L.append(f"| {r['conf']:.2f} or more | {r['detections']} | {r['kilns']} | {r['not_kilns']} | {share} | "
                     f"{found_share} |")
        L.append("")
        best = max((r for r in rows if r["share_kilns"] is not None and r["detections"] >= 10),
                   key=lambda r: r["share_kilns"], default=None)
        if best and best["conf"] != rows[0]["conf"]:
            L.append(f"A higher cut-off wastes less time on false detections but finds fewer kilns: at {best['conf']:.2f} "
                     f"or more, {best['share_kilns']:.0%} of the detections are kilns, but they are only "
                     f"{best['kilns']} of the {s['updated_list']}.")
        low = [t for t in s.get("igp_by_threshold") or [] if t["conf"] < s["conf"] - 1e-9]
        if low:
            t0 = low[0]
            L[-1] += (f" Going lower finds more of the IGP list ({t0['matched']} of {n} at {t0['conf']:.2f}) "
                      f"but gives {t0['detections']} detections to check; the check by eye covered {conf} and above.")
        L.append("")

    # ---- missed
    if y:
        L += [f"### The {y} IGP kilns the model missed", "",
              "| What the model has near the kiln | IGP kilns |", "|---|---:|"]
        for key in ("taken", "weak", "near", "none"):
            c = s["missed_by_reason"].get(key, 0)
            if c:
                text = REASONS[key].format(conf=conf, r=rad, near=NEAR_M)
                L.append(f"| {text[0].upper() + text[1:]} | {c} |")
        L += ["", "[results/lahore-kilns-updated.csv](results/lahore-kilns-updated.csv) gives the reason and the "
              "nearest detection for each one.", ""]
        cp = s["igp_close_pairs"]
        if cp:
            lo, hi = cp[0]["metres"], cp[-1]["metres"]
            both = sum(1 for p in cp if sum(p["found_by_model"]) == 1)
            L.append(f"{len(cp)} pairs of IGP points are only {lo}-{hi} m apart, closer than one kiln is wide "
                     f"(the model's boxes are about {s['typical_kiln_m'][0]} by {s['typical_kiln_m'][1]} m). "
                     f"In {both} of these pairs the model found one point and not the other. If a pair is one kiln "
                     "listed twice, the model's share of the list is a little higher than shown. The updated list "
                     "keeps every IGP point as published; the pairs are in [results/summary.json](results/summary.json).")
        L.append("")

    # ---- kiln type
    if s["type_checked"]:
        parts = []
        for cls in ("FCBK", "Zigzag"):
            t = s["type_by_igp_class"].get(cls)
            if t and t["matched"]:
                parts.append(f"{t['same']} of {t['matched']} {cls if cls == 'FCBK' else cls.lower()} kilns")
        L += ["### Kiln type", "",
              f"Where a detection matches an IGP kiln, the model gives the IGP list's type for {s['type_agrees']} of "
              f"{s['type_checked']} ({pct(s['type_agrees'], s['type_checked'])}): {', but only '.join(parts)}. "
              "At 10 m a zigzag kiln and an FCBK look much alike, a long oval or rectangle about 100 m long, while "
              "the IGP list was checked on high-resolution imagery. Telling the types apart needs a closer look "
              "than Sentinel-2 gives.", ""]

    # ---- SentinelKilnDB
    sk = s.get("sentinelkilndb")
    if sk:
        L += ["### Compared with SentinelKilnDB", "",
              f"SentinelKilnDB labels {sk['kilns_in_district']} kilns in the district on 2023-24 imagery; the model "
              f"never saw them, as every image within 2 km of the district was held out of training. It found "
              f"{sk['matched']} of them ({pct(sk['matched'], sk['kilns_in_district'])}) on the 2026 composite. The "
              "full comparison with both lists is in [results/comparison/](results/comparison/).", ""]

    L += [f"All result files are in [results/](results/), described in [results/README.md](results/README.md). "
          f"Written by step 10 on {s['date']}.", END]
    return "\n".join(L)


# ------------------------------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--district", required=True)
    parser.add_argument("--checked", required=True, help="checked_detections.csv: detection_id, verdict")
    parser.add_argument("--igp", help="IGP csv (default WORK/data/Brick_Kilns_IGP_PK-Main.csv)")
    parser.add_argument("--conf", type=float, default=0.40)
    parser.add_argument("--radius-m", type=float, default=100.0)
    args = parser.parse_args()

    work, repo = os.path.abspath(args.work), os.path.abspath(args.repo)
    res_in = os.path.join(work, "results")
    comp = os.path.join(work, "composite")
    igp_csv = args.igp or os.path.join(work, "data", "Brick_Kilns_IGP_PK-Main.csv")
    for p, step in ((os.path.join(res_in, "kilns_all.geojson"), 7), (os.path.join(comp, "grid.json"), 6), (igp_csv, 3)):
        if not os.path.isfile(p):
            raise SystemExit(f"Missing {p}. Run step {step} first.")
    if not os.path.isfile(args.checked):
        raise SystemExit(f"Missing {args.checked}: list the detections you checked by eye (see scripts/README.md).")
    out = os.path.join(repo, "results")
    images = os.path.join(repo, "images")
    os.makedirs(out, exist_ok=True)
    os.makedirs(images, exist_ok=True)

    # the Google Earth files of step 9, at the same cut-off
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "export_kml.py"),
                    "--results", res_in, "--district", args.district, "--pk", igp_csv,
                    "--conf", str(args.conf), "--radius-m", str(args.radius_m)], check=True, stdout=subprocess.DEVNULL)

    polys = K.load_polygons(args.district)
    dets_all = load_detections(os.path.join(res_in, "kilns_all.geojson"))
    dets = [d for d in dets_all if d["confidence"] >= args.conf]
    igp = X.load_igp(igp_csv, polys)
    pairs = match(dets, igp, args.radius_m)              # {detection index: (IGP index, metres)}
    ref_hit = {j: (i, dd) for i, (j, dd) in pairs.items()}
    with open(os.path.join(comp, "grid.json"), encoding="utf-8") as f:
        days = json.load(f).get("days", [])
    cmp_refs = {}
    cj = os.path.join(res_in, "comparison.json")
    if os.path.isfile(cj):
        with open(cj, encoding="utf-8") as f:
            cmp_refs = json.load(f).get("references", {})
    # which detections SentinelKilnDB also has (only if step 8 compared with it: the quick path doesn't)
    skdb = skdb_matches(os.path.join(res_in, "detections_compared.csv")) if "SentinelKilnDB 2023-24" in cmp_refs else {}

    # ---- the check by eye
    verdicts, warnings = read_checked(args.checked)
    by_id = {d["id"]: d for d in dets_all}
    matched_ids = {dets[i]["id"] for i in pairs}
    adds, not_kilns = [], []
    for det_id, verdict in verdicts.items():
        d = by_id.get(det_id)
        if d is None:
            warnings.append(f"{det_id} is not one of this run's detections: left out")
        elif det_id in matched_ids:
            warnings.append(f"{det_id} matches a kiln in the IGP list, so its verdict is not needed: left out")
        elif verdict == "kiln":
            if d["confidence"] < args.conf:
                warnings.append(f"{det_id} has confidence {d['confidence']:.2f}, under {args.conf:.2f}: added, as it was checked")
            adds.append(d)
        elif d["confidence"] >= args.conf:
            not_kilns.append(d)
    number = lambda d: int("".join(ch for ch in d["id"] if ch.isdigit()) or 0)  # noqa: E731
    adds.sort(key=number)
    not_kilns.sort(key=number)
    add_ids = {d["id"] for d in adds}
    not_ids = {d["id"] for d in not_kilns}
    unchecked = [d["id"] for d in dets if d["id"] not in matched_ids and d["id"] not in add_ids | not_ids]

    add_rows = []
    for k, d in enumerate(adds, start=1):
        add_rows.append({"kiln_id": f"{ADD_PREFIX}{k:02d}", "detection_id": d["id"], "type": d["class"],
                         "confidence": d["confidence"], "lat": d["lat"], "lon": d["lon"],
                         "length_m": d.get("length_m"), "width_m": d.get("width_m"), "bearing_deg": d.get("bearing_deg"),
                         "sentinelkilndb_id": skdb.get(d["id"], ""), "source": ADD_SOURCE,
                         "google_maps": K.google_maps_link(d["lat"], d["lon"]), "ring": d["ring"]})

    # ---- the updated kiln list
    rows, found, missed = [], [], []
    reasons = Counter()
    type_by = {}
    for j, r in enumerate(igp):
        row = {"kiln_id": r["id"], "source": IGP_SOURCE, "type": r["class"], "lat": r["lat"], "lon": r["lon"],
               "found_by_model": "no", "detection_id": "", "detection_type": "", "detection_confidence": "",
               "distance_m": "", "note": "", "google_maps": K.google_maps_link(r["lat"], r["lon"])}
        if j in ref_hit:
            i, dd = ref_hit[j]
            d = dets[i]
            row.update(found_by_model="yes", detection_id=d["id"], detection_type=d["class"],
                       detection_confidence=d["confidence"], distance_m=round(dd))
            found.append(j)
            if r["class"] in ("FCBK", "Zigzag"):
                t = type_by.setdefault(r["class"], {"matched": 0, "same": 0, "model_said": Counter()})
                t["matched"] += 1
                t["same"] += int(d["class"] == r["class"])
                t["model_said"][d["class"]] += 1
        else:
            missed.append(j)
            why, near = miss_reason(r, dets_all, args.conf, args.radius_m)
            reasons[why] += 1
            row["note"] = REASONS[why].format(conf=f"{args.conf:.2f}", r=f"{args.radius_m:.0f}", near=NEAR_M)
            if near:
                nd = dets_all[near[0]]
                row.update(detection_id=f"{nd['id']} (nearest)", detection_type=nd["class"],
                           detection_confidence=nd["confidence"], distance_m=round(near[1]))
        rows.append(row)
    for a in add_rows:
        rows.append({"kiln_id": a["kiln_id"], "source": ADD_SOURCE, "type": a["type"], "lat": a["lat"], "lon": a["lon"],
                     "found_by_model": "yes", "detection_id": a["detection_id"], "detection_type": a["type"],
                     "detection_confidence": a["confidence"], "distance_m": 0,
                     "note": "type from the model" + (f"; also in SentinelKilnDB 2023-24 as {a['sentinelkilndb_id']}"
                                                      if a["sentinelkilndb_id"] else ""),
                     "google_maps": a["google_maps"]})
    fields = ["kiln_id", "source", "type", "lat", "lon", "found_by_model", "detection_id", "detection_type",
              "detection_confidence", "distance_m", "note", "google_maps"]
    K.write_csv(rows, os.path.join(out, "lahore-kilns-updated.csv"), fields)
    K.write_geojson([{"type": "Feature", "properties": {k: r[k] for k in fields},
                      "geometry": {"type": "Point", "coordinates": [r["lon"], r["lat"]]}} for r in rows],
                    os.path.join(out, "lahore-kilns-updated.geojson"))
    add_fields = ["kiln_id", "detection_id", "type", "confidence", "lat", "lon", "length_m", "width_m", "bearing_deg",
                  "sentinelkilndb_id", "source", "google_maps"]
    K.write_csv(add_rows, os.path.join(out, "additional-kilns.csv"), add_fields)
    K.write_geojson([{"type": "Feature", "properties": {k: a[k] for k in add_fields},
                      "geometry": {"type": "Polygon", "coordinates": [a["ring"]]}} for a in add_rows],
                    os.path.join(out, "additional-kilns.geojson"))
    not_rows = [{"detection_id": d["id"], "verdict": "not a kiln", "model_type": d["class"],
                 "confidence": d["confidence"], "lat": d["lat"], "lon": d["lon"], "length_m": d.get("length_m"),
                 "width_m": d.get("width_m"), "bearing_deg": d.get("bearing_deg"),
                 "google_maps": K.google_maps_link(d["lat"], d["lon"]), "ring": d["ring"]} for d in not_kilns]
    not_fields = ["detection_id", "verdict", "model_type", "confidence", "lat", "lon", "length_m", "width_m",
                  "bearing_deg", "google_maps"]
    K.write_csv(not_rows, os.path.join(out, "not-kilns.csv"), not_fields)
    K.write_geojson([{"type": "Feature", "properties": {k: r[k] for k in not_fields},
                      "geometry": {"type": "Polygon", "coordinates": [r["ring"]]}} for r in not_rows],
                    os.path.join(out, "not-kilns.geojson"))

    # the additions in the IGP file's columns, ready to send to the list's authors
    columns, colmap, words, state_word = igp_vocabulary(igp_csv, polys)
    igp_rows = []
    for a in add_rows:
        r = {c: "" for c in columns}
        if colmap["id"]:
            r[colmap["id"]] = a["kiln_id"]
        r[colmap["lat"]] = f"{a['lat']:.6f}"
        r[colmap["lon"]] = f"{a['lon']:.6f}"
        if colmap["type"]:
            r[colmap["type"]] = words.get(a["type"], a["type"])
        if colmap["state"] and state_word:
            r[colmap["state"]] = state_word
        igp_rows.append(r)
    K.write_csv(igp_rows, os.path.join(out, "additional-kilns-igp-format.csv"), columns)

    # Google Earth files
    outline = X.outline_xml(polys)
    pm_found = [X.igp_placemark(igp[j], "igp_found", f"<b>Found by the model</b>: {rows[j]['detection_id']}, "
                                f"{rows[j]['distance_m']} m away") for j in found]
    pm_missed = [X.igp_placemark(igp[j], "igp_missed", f"<b>Not found by the model</b>: {rows[j]['note']}")
                 for j in missed]
    pm_add = []
    for a in add_rows:
        d = dict(by_id[a["detection_id"]], id=f"{a['kiln_id']} ({a['detection_id']})")
        extra = f"; also in SentinelKilnDB 2023-24 ({a['sentinelkilndb_id']})" if a["sentinelkilndb_id"] else ""
        pm_add.append(X.det_placemark(d, "det_new", f"<b>Not in the IGP list</b>; checked by eye: a brick kiln{extra}"))
    pm_not = [X.det_placemark(d, "det_not_kiln", "<b>Not in the IGP list</b>; checked by eye: not a kiln")
              for d in not_kilns]
    rule = (f"IGP list (Hamdani et al. 2025, CC BY 4.0) plus kilns found by a YOLO11 model on Sentinel-2 "
            f"({nice_days(days)}) and checked by eye by Spatialox. spatialox.com")
    X.write_kml(os.path.join(out, "lahore-kilns-updated.kml"), "Lahore District brick kilns, updated list", rule,
                [X.folder("IGP kilns found by the model (green)", pm_found),
                 X.folder("IGP kilns not found by the model (red)", pm_missed),
                 X.folder("Added: kilns missing from the IGP list (yellow)", pm_add, True)], outline)
    X.write_kml(os.path.join(out, "additional-kilns.kml"), "Kilns missing from the IGP list", rule,
                [X.folder("Added: kilns missing from the IGP list (yellow)", pm_add, True)], outline)
    X.write_kml(os.path.join(out, "not-kilns.kml"), "Detections that are not kilns",
                f"Detections with confidence {args.conf:.2f} or more that are not in the IGP list and that the "
                "check by eye found are not brick kilns. Spatialox, spatialox.com",
                [X.folder("Not kilns (violet)", pm_not, True)], outline)

    # ---- numbers
    found_set = set(found)
    sizes = [(d["length_m"], d["width_m"]) for d in dets if d.get("length_m") and d["id"] in matched_ids | add_ids]
    typical = [int(round(float(np.median([s[0] for s in sizes])), -1)), int(round(float(np.median([s[1] for s in sizes])), -1))] if sizes else [0, 0]
    kiln_ids = matched_ids | add_ids
    thresholds = by_threshold(dets, kiln_ids, not_ids, args.conf, len(igp) + len(add_rows))
    type_checked = sum(t["matched"] for t in type_by.values())
    type_agrees = sum(t["same"] for t in type_by.values())
    summary = {
        "date": datetime.date.today().isoformat(), "days": days, "conf": args.conf, "radius_m": args.radius_m,
        "igp_in_district": len(igp), "igp_by_type": dict(Counter(r["class"] for r in igp)),
        "igp_found": len(found), "igp_not_found": len(missed),
        "missed_by_reason": {k: reasons.get(k, 0) for k in REASONS},
        "detections": len(dets), "detections_by_type": dict(Counter(d["class"] for d in dets)),
        "detections_in_igp": len(pairs), "detections_not_in_igp": len(dets) - len(pairs),
        "additions_at_conf": sum(d["confidence"] >= args.conf for d in adds), "updated_list": len(igp) + len(add_rows),
        "share_of_detections_that_are_kilns": None if unchecked else round(len(kiln_ids & {d['id'] for d in dets}) / len(dets), 3) if dets else None,
        "type_checked": type_checked, "type_agrees": type_agrees,
        "type_by_igp_class": {k: {"matched": v["matched"], "same": v["same"], "model_said": dict(v["model_said"])}
                              for k, v in type_by.items()},
        "skdb_available": bool(skdb),
        "additions_in_sentinelkilndb": sum(bool(a["sentinelkilndb_id"]) for a in add_rows),
        "not_kilns_in_sentinelkilndb": sum(bool(skdb.get(d["id"])) for d in not_kilns),
        "by_threshold": thresholds,
        "igp_by_threshold": cmp_refs.get("Pakistan IGP dataset", {}).get("by_threshold"),
        "sentinelkilndb": {k: v for k, v in cmp_refs.get("SentinelKilnDB 2023-24", {}).items() if k != "by_threshold"} or None,
        "igp_close_pairs": close_pairs(igp, found_set), "typical_kiln_m": typical,
        "additions": [{k: a[k] for k in add_fields} for a in add_rows],
        "not_kilns": [{k: r[k] for k in not_fields} for r in not_rows],
        "detections_not_checked": unchecked, "warnings": warnings,
    }

    # ---- copies and figures
    notes = []                                  # printed, not saved in summary.json
    copied, skipped = copy_outputs(work, repo)
    drawn = {}
    if os.path.isfile(os.path.join(comp, "composite_preview.jpg")):
        draw_map(os.path.join(images, "results-map.jpg"), comp, polys, igp, found, missed, add_rows, not_kilns, days)
        drawn["map"] = "images/results-map.jpg"
    if dets and (adds or not_kilns):
        draw_confidence(os.path.join(images, "confidence.png"), dets, matched_ids, add_ids, not_ids, args.conf)
        drawn["confidence"] = "images/confidence.png"
    crop = composite_crops(comp)
    if crop:
        grid = load_grid(comp)
        if add_rows:
            gallery_of_additions(os.path.join(images, "additional-kilns.png"), add_rows, crop, grid)
        if not_kilns:
            gallery_of_not_kilns(os.path.join(images, "not-kilns.png"), not_kilns, crop, grid)
    else:
        notes.append("composite_visual.jpg not found: the picture galleries were not redrawn")
    for key, name in (("additions", "additional-kilns.png"), ("not_kilns", "not-kilns.png")):
        if os.path.isfile(os.path.join(images, name)):
            drawn[key] = f"images/{name}"

    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    readme = os.path.join(repo, "README.md")
    if os.path.isfile(readme):
        text = open(readme, encoding="utf-8").read()
        if START in text and END in text:
            a, b = text.index(START), text.index(END) + len(END)
            with open(readme, "w", encoding="utf-8") as f:
                f.write(text[:a] + results_block(summary, drawn) + text[b:])
        else:
            notes.append("README.md has no results markers, so the numbers were not written into it")

    print(f"IGP kilns in the district: {len(igp)}; found by the model: {len(found)} ({pct(len(found), len(igp))}); "
          f"not found: {len(missed)}")
    print(f"Detections at {args.conf:.2f} or more: {len(dets)}; in the IGP list: {len(pairs)}; checked by eye: "
          f"{summary['additions_at_conf']} kilns, {len(not_kilns)} not kilns; not checked: {len(unchecked)}")
    print(f"Updated kiln list: {summary['updated_list']} kilns")
    print(f"Copied {len(copied)} files into {repo}")
    for s in skipped:
        print("  skipped:", s)
    for w in warnings + notes:
        print("  note:", w)


if __name__ == "__main__":
    main()
