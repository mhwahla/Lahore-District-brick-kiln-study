#!/usr/bin/env python3
"""Write Google Earth files (KML) that compare the detected kilns with the Pakistan IGP kiln list.

    export_kml.py --results RESULTS_DIR --district lahore-district.geojson --pk Brick_Kilns_IGP_PK-Main.csv
                  [--conf 0.40] [--radius-m 100]

Reads kilns_all.geojson from step 7 and the IGP list (Hamdani et al. 2025, Zenodo
10.5281/zenodo.14038648, CC BY 4.0). A detection at or above --conf and an IGP kiln match when
their centres are within --radius-m (each matched once, closest pairs first, as in step 8).

Writes to RESULTS_DIR:
  igp_kilns.kml         every IGP kiln in the district: green = detected, red = not detected
  igp_not_detected.kml  only the IGP kilns the model did not find
  detected_kilns.kml    the model's kilns (box and pin): cyan = also in the IGP list, yellow = not in it
  kilns_vs_igp.kml      all of the above in one file, in folders that can be switched on and off
The IGP list is older than the 2026 imagery, so a red or yellow kiln is one to look at, not
proof of a mistake: kilns get built, demolished and rebuilt as zigzag kilns.
"""

from __future__ import annotations

import argparse
import json
import os
from html import escape

import numpy as np

import kilnlib as K
from compare_and_map import load_detections, match

# KML colours are aabbggrr
STYLES = {
    "igp_found": ("ff5ad23c", "IGP kiln, detected"),
    "igp_missed": ("ff3c3ceb", "IGP kiln, not detected"),
    "det_matched": ("ffeed322", "Detected, also in the IGP list"),
    "det_new": ("ff0ad6ff", "Detected, not in the IGP list"),
    "det_not_kiln": ("ffef8798", "Detected, checked by eye: not a kiln"),
}
ICON = "http://maps.google.com/mapfiles/kml/shapes/placemark_circle.png"


def load_igp(path, polys):
    """IGP kilns inside the district: id, type, lat, lon."""
    import pandas as pd

    df = pd.read_csv(path, encoding="utf-8-sig")       # the Zenodo file may start with a byte-order mark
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
        out.append({"id": str(row[ident]) if ident else f"IGP-{i + 1}", "class": kind,
                    "lat": float(row[lat]), "lon": float(row[lon])})
    return out


def nearest(lat, lon, pts, max_m):
    """(index, metres) of the nearest point within max_m, or None."""
    if not pts:
        return None
    plat = np.array([p["lat"] for p in pts]); plon = np.array([p["lon"] for p in pts])
    d = K.haversine_m(lat, lon, plat, plon)
    j = int(np.argmin(d))
    return (j, float(d[j])) if d[j] <= max_m else None


def style_xml():
    out = []
    for sid, (colour, _) in STYLES.items():
        out.append(f'<Style id="{sid}"><IconStyle><color>{colour}</color><scale>0.9</scale>'
                   f"<Icon><href>{ICON}</href></Icon></IconStyle><LabelStyle><scale>0</scale></LabelStyle>"
                   f"<LineStyle><color>{colour}</color><width>2.5</width></LineStyle>"
                   f"<PolyStyle><color>40{colour[2:]}</color></PolyStyle></Style>")
    out.append('<Style id="outline"><LineStyle><color>ffffffff</color><width>2</width></LineStyle>'
               "<PolyStyle><fill>0</fill></PolyStyle></Style>")
    return "".join(out)


def outline_xml(polys):
    parts = []
    for poly in polys:
        coords = " ".join(f"{x:.6f},{y:.6f},0" for x, y in poly[0])
        parts.append(f"<Polygon><outerBoundaryIs><LinearRing><coordinates>{coords}</coordinates>"
                     "</LinearRing></outerBoundaryIs></Polygon>")
    return ("<Folder><name>Lahore District outline</name><Placemark><name>Lahore District</name>"
            f"<styleUrl>#outline</styleUrl><MultiGeometry>{''.join(parts)}</MultiGeometry></Placemark></Folder>")


def maps_link(lat, lon):
    url = K.google_maps_link(lat, lon)
    return f'<a href="{url}">Open in Google Maps (satellite)</a>'


def igp_placemark(r, style, status):
    desc = (f"IGP list id: {escape(r['id'])}<br/>Type in the IGP list: {escape(r['class'])}<br/>{status}<br/>"
            f"Location: {r['lat']:.5f}, {r['lon']:.5f}<br/>{maps_link(r['lat'], r['lon'])}")
    return (f"<Placemark><name>{escape(r['id'])} {escape(r['class'])}</name>"
            f"<description><![CDATA[{desc}]]></description><styleUrl>#{style}</styleUrl>"
            f"<Point><coordinates>{r['lon']:.7f},{r['lat']:.7f},0</coordinates></Point></Placemark>")


def det_placemark(d, style, status):
    ring = " ".join(f"{x:.7f},{y:.7f},0" for x, y in d["ring"])
    size = f"{d['length_m']:.0f} x {d['width_m']:.0f} m" if "length_m" in d else "?"
    desc = (f"Detection {escape(str(d['id']))}<br/>Kiln type (model): {escape(d['class'])}<br/>"
            f"Confidence: {d['confidence']:.2f}<br/>Size: {size}<br/>{status}<br/>"
            f"Location: {d['lat']:.5f}, {d['lon']:.5f}<br/>{maps_link(d['lat'], d['lon'])}")
    return (f"<Placemark><name>{escape(str(d['id']))} {escape(d['class'])} {d['confidence']:.2f}</name>"
            f"<description><![CDATA[{desc}]]></description><styleUrl>#{style}</styleUrl><MultiGeometry>"
            f"<Point><coordinates>{d['lon']:.7f},{d['lat']:.7f},0</coordinates></Point>"
            f"<Polygon><outerBoundaryIs><LinearRing><coordinates>{ring}</coordinates></LinearRing>"
            "</outerBoundaryIs></Polygon></MultiGeometry></Placemark>")


def folder(name, placemarks, open_=False):
    return (f"<Folder><name>{escape(name)} ({len(placemarks)})</name><open>{1 if open_ else 0}</open>"
            f"{''.join(placemarks)}</Folder>")


def write_kml(path, title, desc, folders, outline):
    with open(path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
                f"<name>{escape(title)}</name><description><![CDATA[{desc}]]></description><open>1</open>"
                f"{style_xml()}{''.join(folders)}{outline}</Document></kml>\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", required=True)
    parser.add_argument("--district", required=True)
    parser.add_argument("--pk", required=True, help="Brick_Kilns_IGP_PK-Main.csv")
    parser.add_argument("--conf", type=float, default=0.40)
    parser.add_argument("--radius-m", type=float, default=100.0)
    args = parser.parse_args()

    det_path = os.path.join(args.results, "kilns_all.geojson")
    if not os.path.isfile(det_path):
        raise SystemExit(f"No detections in {args.results}. Run step 7 (07-ubuntu-detect-kilns.sh) first.")
    if not os.path.isfile(args.pk):
        raise SystemExit(f"No IGP kiln list at {args.pk}. Run step 3 (03-ubuntu-download-training-data.sh) first.")
    polys = K.load_polygons(args.district)
    dets_all = load_detections(det_path)
    dets = [d for d in dets_all if d["confidence"] >= args.conf]
    igp = load_igp(args.pk, polys)
    pairs = match(dets, igp, args.radius_m)                    # {det index: (igp index, metres)}
    ref_hit = {j: (i, dd) for i, (j, dd) in pairs.items()}

    igp_found, igp_missed, det_matched, det_new = [], [], [], []
    for j, r in enumerate(igp):
        if j in ref_hit:
            i, dd = ref_hit[j]
            d = dets[i]
            status = (f"<b>Detected</b>: {escape(str(d['id']))}, {dd:.0f} m away, model type {escape(d['class'])}, "
                      f"confidence {d['confidence']:.2f}")
            igp_found.append(igp_placemark(r, "igp_found", status))
        else:
            near = nearest(r["lat"], r["lon"], dets_all, 300)
            if near:
                d = dets_all[near[0]]
                status = (f"<b>Not detected</b> at confidence {args.conf:.2f} or more. Nearest detection at any "
                          f"confidence: {escape(str(d['id']))}, {near[1]:.0f} m away, confidence {d['confidence']:.2f}")
            else:
                status = f"<b>Not detected</b>: no detection of any confidence within 300 m"
            igp_missed.append(igp_placemark(r, "igp_missed", status))
    for i, d in enumerate(dets):
        if i in pairs:
            j, dd = pairs[i]
            status = f"<b>In the IGP list</b>: {escape(igp[j]['id'])} ({escape(igp[j]['class'])}), {dd:.0f} m away"
            det_matched.append(det_placemark(d, "det_matched", status))
        else:
            near = nearest(d["lat"], d["lon"], igp, 1000)
            extra = f"nearest IGP kiln {near[1]:.0f} m away" if near else "no IGP kiln within 1 km"
            det_new.append(det_placemark(d, "det_new", f"<b>Not in the IGP list</b> ({extra})"))

    rule = (f"Detections with confidence {args.conf:.2f} or more; a detection and an IGP kiln match when their "
            f"centres are within {args.radius_m:.0f} m. IGP list: Hamdani et al. 2025, CC BY 4.0. "
            "Kilns change over time, so a mismatch is something to check, not proof of an error.")
    outline = outline_xml(polys)
    f_found = folder("IGP kilns detected (green)", igp_found)
    f_missed = folder("IGP kilns not detected (red)", igp_missed, True)
    f_match = folder("Detected kilns also in the IGP list (cyan)", det_matched)
    f_new = folder("Detected kilns not in the IGP list (yellow)", det_new, True)
    out = args.results
    write_kml(os.path.join(out, "igp_kilns.kml"), "IGP kilns in Lahore District", rule, [f_found, f_missed], outline)
    write_kml(os.path.join(out, "igp_not_detected.kml"), "IGP kilns the model did not detect", rule, [f_missed], outline)
    write_kml(os.path.join(out, "detected_kilns.kml"), "Kilns detected in Lahore District", rule, [f_match, f_new], outline)
    write_kml(os.path.join(out, "kilns_vs_igp.kml"), "Lahore kilns: detected vs IGP list", rule,
              [f_found, f_missed, f_match, f_new], outline)

    n = len(igp)
    print(f"IGP kilns in the district: {n}")
    print(f"  detected:     {len(igp_found)}" + (f" ({len(igp_found) / n:.0%})" if n else ""))
    print(f"  not detected: {len(igp_missed)}")
    print(f"Detections at confidence {args.conf:.2f} or more: {len(dets)}")
    print(f"  also in the IGP list: {len(det_matched)}")
    print(f"  not in the IGP list:  {len(det_new)}")
    print("Wrote igp_kilns.kml, igp_not_detected.kml, detected_kilns.kml and kilns_vs_igp.kml to " + out)
    json.dump({"conf": args.conf, "radius_m": args.radius_m, "igp_in_district": n, "igp_detected": len(igp_found),
               "igp_not_detected": len(igp_missed), "detections": len(dets), "detections_in_igp": len(det_matched),
               "detections_not_in_igp": len(det_new)}, open(os.path.join(out, "kml_summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
