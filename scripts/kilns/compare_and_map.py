#!/usr/bin/env python3
"""Compare the detected kilns with published kiln lists, and draw the maps.

    compare_and_map.py --results RESULTS_DIR --composite COMPOSITE_DIR --district lahore-district.geojson
                       [--skdb lahore_reference_sentinelkilndb.geojson] [--pk Brick_Kilns_IGP_PK-Main.csv]

Two reference lists, both older than the 2026 imagery:
  SentinelKilnDB's labelled kilns in the district (images from Nov 2023 - Feb 2024), which
  training never saw, and the Brick Kiln Dataset for Pakistan's IGP Region (Hamdani et al.
  2025, Zenodo 10.5281/zenodo.14038648, CC BY 4.0).
A detection and a reference kiln match when their centres are within --radius-m. Kilns are
built and demolished, so a mismatch is something to look at, not proof of an error.

Writes comparison.md and .json, detections_compared.csv, references_not_found.csv,
kilns_map.html (open it in a browser), kilns_map.png and review.html with a picture of every kiln.
"""

from __future__ import annotations

import argparse
import html
import json
import os
from collections import Counter

import numpy as np

import kilnlib as K

THRESHOLDS = (0.25, 0.3, 0.4, 0.5, 0.6)
COLOURS = {"FCBK": "#ff6b1f", "Zigzag": "#2fbf5f", "CFCBK": "#c84cd0"}


def load_detections(path):
    with open(path, encoding="utf-8") as f:
        feats = json.load(f)["features"]
    return [dict(f["properties"], ring=f["geometry"]["coordinates"][0]) for f in feats]


def load_skdb(path, polys):
    if not path or not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        feats = json.load(f)["features"]
    return [{"id": f["properties"]["id"], "class": f["properties"]["class"], "lat": f["properties"]["lat"],
             "lon": f["properties"]["lon"], "ring": f["geometry"]["coordinates"][0]} for f in feats]


def load_pk(path, polys):
    """Kilns of the Pakistan IGP dataset inside the district."""
    if not path or not os.path.isfile(path):
        return []
    import pandas as pd

    df = pd.read_csv(path, encoding="utf-8-sig")  # the Zenodo file may start with a byte-order mark
    cols = {c.lower().strip(): c for c in df.columns}
    lat = next((cols[c] for c in ("lat", "latitude", "y") if c in cols), None)
    lon = next((cols[c] for c in ("lon", "long", "longitude", "x") if c in cols), None)
    typ = next((cols[c] for c in ("type", "class", "kiln_type") if c in cols), None)
    ident = next((cols[c] for c in ("id", "fid", "kiln_id") if c in cols), None)
    if lat is None or lon is None:
        raise SystemExit(f"{path}: no latitude and longitude columns in {list(df.columns)}")
    inside = K.points_in_polygons(df[lon].to_numpy(float), df[lat].to_numpy(float), polys)
    out = []
    for i, row in df[inside].reset_index(drop=True).iterrows():
        kind = K.kiln_type(row[typ]) if typ else "?"
        out.append({"id": f"PK-{row[ident]}" if ident else f"PK-{i + 1}", "class": kind,
                    "lat": float(row[lat]), "lon": float(row[lon])})
    return out


def match(dets, refs, radius_m):
    """One-to-one matching by centre distance. Returns {det index: (ref index, metres)}."""
    if not dets or not refs:
        return {}
    dlat = np.array([d["lat"] for d in dets]); dlon = np.array([d["lon"] for d in dets])
    rlat = np.array([r["lat"] for r in refs]); rlon = np.array([r["lon"] for r in refs])
    pairs = []
    for i in range(len(dets)):
        near = np.nonzero((np.abs(rlat - dlat[i]) < 0.002) & (np.abs(rlon - dlon[i]) < 0.0025))[0]
        if near.size:
            dist = K.haversine_m(dlat[i], dlon[i], rlat[near], rlon[near])
            pairs += [(float(dd), i, int(j)) for dd, j in zip(dist, near) if dd <= radius_m]
    pairs.sort()
    used_d, used_r, out = set(), set(), {}
    for dd, i, j in pairs:
        if i not in used_d and j not in used_r:
            used_d.add(i); used_r.add(j); out[i] = (j, dd)
    return out


def agreement_table(dets_all, refs, radius_m):
    rows = []
    for t in THRESHOLDS:
        dets = [d for d in dets_all if d["confidence"] >= t]
        m = match(dets, refs, radius_m)
        rows.append({"conf": t, "detections": len(dets), "matched": len(m),
                     "share_of_detections_in_list": round(len(m) / len(dets), 3) if dets else None,
                     "share_of_list_found": round(len(m) / len(refs), 3) if refs else None})
    return rows


def crop(visual, grid, lat, lon, ring=None, half=20, zoom=4, colour=(255, 214, 10)):
    from PIL import Image, ImageDraw

    cx, cy = int(grid.x_of(lon)), int(grid.y_of(lat))
    y0, x0 = max(cy - half, 0), max(cx - half, 0)
    tile = visual[y0:cy + half, x0:cx + half]
    img = Image.fromarray(np.ascontiguousarray(tile)).resize((tile.shape[1] * zoom, tile.shape[0] * zoom), Image.NEAREST)
    if ring is not None:
        d = ImageDraw.Draw(img)
        pts = [((grid.x_of(x) - x0) * zoom, (grid.y_of(y) - y0) * zoom) for x, y in ring]
        d.line(pts, fill=colour, width=2)
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", required=True)
    parser.add_argument("--composite", required=True)
    parser.add_argument("--district", required=True)
    parser.add_argument("--skdb")
    parser.add_argument("--pk")
    parser.add_argument("--report-conf", type=float, default=0.40)
    parser.add_argument("--radius-m", type=float, default=100.0)
    args = parser.parse_args()

    polys = K.load_polygons(args.district)
    if not os.path.isfile(os.path.join(args.results, "kilns_all.geojson")):
        raise SystemExit(f"No detections in {args.results}. Run step 7 (07-ubuntu-detect-kilns.sh) first.")
    dets_all = load_detections(os.path.join(args.results, "kilns_all.geojson"))
    dets = [d for d in dets_all if d["confidence"] >= args.report_conf]
    refs = {"SentinelKilnDB 2023-24": load_skdb(args.skdb, polys), "Pakistan IGP dataset": load_pk(args.pk, polys)}
    with open(os.path.join(args.composite, "grid.json"), encoding="utf-8") as f:
        meta = json.load(f)
    grid = K.Grid.from_dict(meta["grid"])

    summary = {"days": meta["days"], "report_conf": args.report_conf, "radius_m": args.radius_m,
               "detections": len(dets), "detections_by_class": dict(Counter(d["class"] for d in dets)),
               "references": {}}
    matches = {}
    for name, rs in refs.items():
        if not rs:
            continue
        m = match(dets, rs, args.radius_m)
        matches[name] = m
        same = sum(1 for i, (j, _) in m.items() if dets[i]["class"].lower() == rs[j]["class"].lower())
        summary["references"][name] = {
            "kilns_in_district": len(rs), "by_class": dict(Counter(r["class"] for r in rs)),
            "matched": len(m), "share_of_detections_in_list": round(len(m) / len(dets), 3) if dets else None,
            "share_of_list_found": round(len(m) / len(rs), 3), "same_class_when_matched": same,
            "by_threshold": agreement_table(dets_all, rs, args.radius_m)}

    # per-detection table
    rows = []
    in_any = set()
    for i, d in enumerate(dets):
        row = {k: d[k] for k in ("id", "class", "confidence", "lat", "lon", "length_m", "width_m", "bearing_deg")}
        for name, m in matches.items():
            key = "skdb" if name.startswith("Sentinel") else "pk"
            if i in m:
                j, dist = m[i]
                row[f"{key}_match"] = refs[name][j]["id"]
                row[f"{key}_class"] = refs[name][j]["class"]
                row[f"{key}_metres"] = round(dist)
                in_any.add(i)
        row["in_a_reference_list"] = i in in_any
        row["google_maps"] = K.google_maps_link(d["lat"], d["lon"])
        rows.append(row)
    fields = ["id", "class", "confidence", "lat", "lon", "length_m", "width_m", "bearing_deg", "skdb_match",
              "skdb_class", "skdb_metres", "pk_match", "pk_class", "pk_metres", "in_a_reference_list", "google_maps"]
    K.write_csv(rows, os.path.join(args.results, "detections_compared.csv"), fields)
    summary["detections_in_no_list"] = len(dets) - len(in_any)

    missed = []
    for name, rs in refs.items():
        found = {j for j, _ in matches.get(name, {}).values()}
        for j, r in enumerate(rs):
            if j not in found:
                missed.append({"list": name, "id": r["id"], "class": r["class"], "lat": r["lat"], "lon": r["lon"],
                               "google_maps": K.google_maps_link(r["lat"], r["lon"])})
    K.write_csv(missed, os.path.join(args.results, "references_not_found.csv"),
                ["list", "id", "class", "lat", "lon", "google_maps"])

    with open(os.path.join(args.results, "comparison.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    write_markdown(summary, os.path.join(args.results, "comparison.md"))
    write_html_map(dets, refs, meta, args.composite, os.path.join(args.results, "kilns_map.html"))
    write_png_map(dets, polys, grid, meta, args.composite, os.path.join(args.results, "kilns_map.png"))
    write_review(rows, missed, dets, grid, args.composite, args.results)
    print(open(os.path.join(args.results, "comparison.md"), encoding="utf-8").read())


def write_markdown(s, path):
    lines = [f"# Brick kilns detected in Lahore District", "",
             f"Sentinel-2 composite of {', '.join(s['days'])}. Confidence {s['report_conf']} or higher.", "",
             f"**{s['detections']} kilns detected**: " +
             ", ".join(f"{v} {k}" for k, v in sorted(s["detections_by_class"].items())) + ".", ""]
    for name, r in s["references"].items():
        lines += [f"## Compared with {name}", "",
                  f"- Kilns in the list inside the district: {r['kilns_in_district']} "
                  f"({', '.join(f'{v} {k}' for k, v in sorted(r['by_class'].items()))})",
                  f"- Matched within {s['radius_m']:.0f} m: {r['matched']}",
                  f"- Share of the list found: {r['share_of_list_found']:.0%}",
                  f"- Share of detections that are in the list: "
                  f"{r['share_of_detections_in_list']:.0%}" if r["share_of_detections_in_list"] is not None else "",
                  f"- Same kiln type when matched: {r['same_class_when_matched']} of {r['matched']}", "",
                  "| Confidence | Detections | Matched | In list | List found |", "|---|---|---|---|---|"]
        for t in r["by_threshold"]:
            a = "" if t["share_of_detections_in_list"] is None else f"{t['share_of_detections_in_list']:.0%}"
            b = "" if t["share_of_list_found"] is None else f"{t['share_of_list_found']:.0%}"
            lines.append(f"| {t['conf']} | {t['detections']} | {t['matched']} | {a} | {b} |")
        lines.append("")
    lines += [f"Detections in neither list: {s['detections_in_no_list']}. These are new kilns, kilns the lists "
              "missed, or false detections: check them in review.html.", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(x for x in lines if x is not None))


def write_html_map(dets, refs, meta, composite_dir, path):
    with open(os.path.join(composite_dir, "composite_preview.json"), encoding="utf-8") as f:
        prev = json.load(f)
    w, s, e, n = prev["bounds"]
    import shutil

    preview = "composite_preview.jpg"  # copied beside the page so the browser finds it
    shutil.copyfile(os.path.join(composite_dir, preview), os.path.join(os.path.dirname(path), preview))
    det_fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [d["ring"]]},
         "properties": {"id": d["id"], "class": d["class"], "confidence": d["confidence"],
                        "lat": d["lat"], "lon": d["lon"]}} for d in dets]}
    skdb = refs.get("SentinelKilnDB 2023-24", [])
    skdb_fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [r["ring"]]},
         "properties": {"id": r["id"], "class": r["class"]}} for r in skdb]}
    pk = [{"id": r["id"], "class": r["class"], "lat": r["lat"], "lon": r["lon"]} for r in refs.get("Pakistan IGP dataset", [])]
    days = ", ".join(meta["days"])
    page = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Brick kilns, Lahore District</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#map{{height:100%;margin:0}} .legend{{background:#fff;padding:8px 10px;font:13px sans-serif;line-height:1.5;border-radius:4px}}
.legend i{{display:inline-block;width:12px;height:12px;margin-right:6px;vertical-align:-1px}}</style></head>
<body><div id="map"></div><script>
const dets = {json.dumps(det_fc)};
const skdb = {json.dumps(skdb_fc)};
const pk = {json.dumps(pk)};
const colours = {json.dumps(COLOURS)};
const map = L.map('map');
const osm = L.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{maxZoom: 19,
  attribution: '&copy; OpenStreetMap contributors'}}).addTo(map);
const s2 = L.imageOverlay('{html.escape(preview)}', [[{s}, {w}], [{n}, {e}]],
  {{attribution: 'Contains modified Copernicus Sentinel data 2026'}}).addTo(map);
const detLayer = L.geoJSON(dets, {{style: f => ({{color: colours[f.properties.class] || '#ffd60a', weight: 2, fillOpacity: 0.25}}),
  onEachFeature: (f, l) => l.bindPopup(`<b>${{f.properties.id}}</b> ${{f.properties.class}}<br>confidence ${{f.properties.confidence.toFixed(2)}}<br>` +
    `${{f.properties.lat.toFixed(5)}}, ${{f.properties.lon.toFixed(5)}}<br>` +
    `<a target="_blank" href="https://www.google.com/maps/@${{f.properties.lat}},${{f.properties.lon}},400m/data=!3m1!1e3">Google Maps satellite view</a>`)}}).addTo(map);
const skdbLayer = L.geoJSON(skdb, {{style: {{color: '#1e90ff', weight: 1, dashArray: '3 3', fill: false}},
  onEachFeature: (f, l) => l.bindPopup(`${{f.properties.id}} ${{f.properties.class}} (SentinelKilnDB 2023-24)`)}});
const pkLayer = L.layerGroup(pk.map(p => L.circleMarker([p.lat, p.lon], {{radius: 3, color: '#00d0ff', weight: 1, fillOpacity: 0.9}})
  .bindPopup(`${{p.id}} ${{p.class}} (Pakistan IGP dataset)`)));
L.control.layers({{'OpenStreetMap': osm}}, {{'Sentinel-2 composite ({days})': s2, 'Detected kilns': detLayer,
  'SentinelKilnDB 2023-24': skdbLayer, 'Pakistan IGP dataset': pkLayer}}, {{collapsed: false}}).addTo(map);
map.fitBounds([[{s}, {w}], [{n}, {e}]]);
const legend = L.control({{position: 'bottomleft'}});
legend.onAdd = () => {{ const d = L.DomUtil.create('div', 'legend');
  d.innerHTML = '<b>Detected kilns: ' + dets.features.length + '</b><br>' + Object.entries(colours).map(([k, c]) =>
    `<i style="background:${{c}}"></i>${{k}}`).join('<br>') + '<br><i style="border:1px dashed #1e90ff"></i>SentinelKilnDB 2023-24' +
    '<br><i style="background:#00d0ff;border-radius:6px"></i>Pakistan IGP dataset'; return d; }};
legend.addTo(map);
</script></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)


def write_png_map(dets, polys, grid, meta, composite_dir, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    img = Image.open(os.path.join(composite_dir, "composite_preview.jpg"))
    w, s, e, n = grid.bounds()
    fig, ax = plt.subplots(figsize=(12, 10.5), dpi=150)
    ax.imshow(np.asarray(img), extent=[w, e, s, n], aspect=1 / np.cos(np.radians((s + n) / 2)))
    for poly in polys:
        r = np.asarray(poly[0])
        ax.plot(r[:, 0], r[:, 1], color="white", lw=1.4)
    for cls, colour in COLOURS.items():
        pts = [(d["lon"], d["lat"]) for d in dets if d["class"] == cls]
        if pts:
            p = np.array(pts)
            ax.scatter(p[:, 0], p[:, 1], s=14, c=colour, edgecolors="black", linewidths=0.4, label=f"{cls}: {len(pts)}")
    ax.set_xlim(w, e); ax.set_ylim(s, n)
    ax.set_title(f"Brick kilns detected in Lahore District: {len(dets)}\nSentinel-2 composite, {', '.join(meta['days'])}",
                 fontsize=13)
    ax.legend(loc="lower right", fontsize=10, framealpha=0.9)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.text(0.01, 0.01, "Contains modified Copernicus Sentinel data 2026. District outline: OpenStreetMap contributors.",
            transform=ax.transAxes, fontsize=7, color="white")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_review(rows, missed, dets, grid, composite_dir, out_dir):
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    visual = np.asarray(Image.open(os.path.join(composite_dir, "composite_visual.jpg")))
    pics = os.path.join(out_dir, "review")
    os.makedirs(pics, exist_ok=True)
    cards = []
    for row, d in zip(rows, dets):
        name = f"{d['id']}.png"
        crop(visual, grid, d["lat"], d["lon"], d["ring"]).save(os.path.join(pics, name))
        tag = "in a list" if row["in_a_reference_list"] else "in no list"
        border = "#2fbf5f" if row["in_a_reference_list"] else "#ff9f1a"
        cards.append(f'<div class="c" style="border-color:{border}"><a target="_blank" href="{row["google_maps"]}">'
                     f'<img src="review/{name}"></a><b>{d["id"]}</b> {d["class"]} {d["confidence"]:.2f}<br>{tag}</div>')
    missed_cards = []
    for r in missed:
        name = f"ref-{r['id']}.png"
        crop(visual, grid, r["lat"], r["lon"], None).save(os.path.join(pics, name))
        missed_cards.append(f'<div class="c" style="border-color:#1e90ff"><a target="_blank" href="{r["google_maps"]}">'
                            f'<img src="review/{name}"></a><b>{html.escape(r["id"])}</b> {html.escape(r["class"])}'
                            f'<br>{html.escape(r["list"])}</div>')
    page = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Kiln review</title><style>"
            "body{font:13px sans-serif;margin:16px} .c{display:inline-block;width:172px;margin:4px;padding:4px;"
            "border:3px solid;vertical-align:top} .c img{width:160px;height:160px;image-rendering:pixelated}</style>"
            "</head><body><h2>Detected kilns, most confident first</h2>"
            "<p>Each picture is about 400 m across, from the Sentinel-2 composite. Green border: in a reference "
            "list. Orange: in no list, so check it. Click a picture for the Google Maps satellite view.</p>"
            + "".join(cards) + f"<h2>Reference kilns not detected ({len(missed)})</h2>"
            "<p>Demolished since the list was made, missed by the model, or not a kiln.</p>"
            + "".join(missed_cards) + "</body></html>")
    with open(os.path.join(out_dir, "review.html"), "w", encoding="utf-8") as f:
        f.write(page)


if __name__ == "__main__":
    main()
