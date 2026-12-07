#!/usr/bin/env python3
"""Check the pipeline end to end on made-up data, with no download and no trained model.

    selftest.py [--keep DIR]

It writes two small fake Sentinel-2 tiles for three days, with reddish kiln-shaped rectangles
at known places, a cloud over one kiln on one day and a gap on another; builds the composite;
finds the rectangles with a stand-in for the model; merges the copies found in overlapping
patches; and compares the result with fake reference lists. It checks that every kiln is found
once, within 20 m of where it was drawn, and that the reports are written.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kilnlib as K  # noqa: E402

DAYS = ("20261018", "20261028", "20261107")
DISTRICT = [[74.300, 31.400], [74.360, 31.400], [74.360, 31.452], [74.300, 31.452], [74.300, 31.400]]


def write_product(scenes, tile, day, geo, bands):
    import cv2

    name = f"S2B_MSIL2A_{day}T053929_N0513_R005_T{tile}_{day}T092239.SAFE"
    gran = os.path.join(scenes, name, "GRANULE", f"L2A_T{tile}_A000001_{day}T054808")
    os.makedirs(os.path.join(gran, "IMG_DATA", "R10m"), exist_ok=True)
    with open(os.path.join(gran, "MTD_TL.xml"), "w") as f:
        f.write(f"""<?xml version="1.0"?><n1:Level-2A_Tile_ID xmlns:n1="x"><n1:Geometric_Info><Tile_Geocoding>
<HORIZONTAL_CS_NAME>WGS84 / UTM zone {geo['zone']}N</HORIZONTAL_CS_NAME>
<HORIZONTAL_CS_CODE>EPSG:326{geo['zone']}</HORIZONTAL_CS_CODE>
<Size resolution="10"><NROWS>{geo['nrows']}</NROWS><NCOLS>{geo['ncols']}</NCOLS></Size>
<Geoposition resolution="10"><ULX>{geo['ulx']:.0f}</ULX><ULY>{geo['uly']:.0f}</ULY><XDIM>10</XDIM><YDIM>-10</YDIM></Geoposition>
</Tile_Geocoding></n1:Geometric_Info></n1:Level-2A_Tile_ID>""")
    with open(os.path.join(scenes, name, "MTD_MSIL2A.xml"), "w") as f:
        f.write("<x><Cloud_Coverage_Assessment>0.0</Cloud_Coverage_Assessment></x>")
    for band, arr in bands.items():
        path = os.path.join(gran, "IMG_DATA", "R10m", f"T{tile}_{day}T053929_{band}_10m.jp2")
        ok = False
        try:
            ok = cv2.imwrite(path, arr, [cv2.IMWRITE_JPEG2000_COMPRESSION_X1000, 1000])  # lossless
        except cv2.error:
            ok = False
        if not ok:  # this OpenCV has no JPEG 2000 writer; Pillow's is lossless too
            from PIL import Image

            Image.fromarray(arr).save(path, irreversible=False)
        if not np.array_equal(K.read_jp2(path), arr):
            raise SystemExit("JPEG 2000 bands don't read back unchanged; the JPEG 2000 library is missing or broken")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--keep", help="write the test files here and keep them")
    args = parser.parse_args()
    work = args.keep or tempfile.mkdtemp(prefix="kiln-selftest-")
    os.makedirs(work, exist_ok=True)
    scenes = os.path.join(work, "scenes")
    district = os.path.join(work, "district.geojson")
    with open(district, "w") as f:
        json.dump({"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [DISTRICT]}}, f)
    polys = K.load_polygons(district)
    grid = K.Grid.around(*K.polygons_bounds(polys))

    # kilns at grid pixel positions; two sit on patch overlaps so two or four patches see them
    # (patches start every 98 pixels: 0, 98, 196, 294, ... so 226, 322 and 518 sit where patches overlap)
    spots = [(226, 226, 140, "FCBK"), (322, 322, 25, "FCBK"), (322, 560, 0, "Zigzag"), (518, 420, 100, "Zigzag"),
             (700, 650, 35, "FCBK"), (420, 700, 160, "FCBK"), (60, 60, 70, "FCBK"), (5000, 5000, 0, "FCBK")]
    kilns = []
    for x, y, bearing, kind in spots:
        if x < grid.width and y < grid.height:
            kilns.append({"lon": float(grid.lon_of(x)), "lat": float(grid.lat_of(y)), "bearing": bearing, "kind": kind})
    zone = 43
    e_w, n_s = K.utm_forward(grid.lat_of(grid.height), grid.lon_of(0), zone)
    e_e, n_n = K.utm_forward(grid.lat_of(0), grid.lon_of(grid.width), zone)
    e0 = math.floor((min(e_w, K.utm_forward(grid.lat_of(0), grid.lon_of(0), zone)[0]) - 500) / 10) * 10
    e1 = math.ceil((max(e_e, K.utm_forward(grid.lat_of(grid.height), grid.lon_of(grid.width), zone)[0]) + 500) / 10) * 10
    n0, n1 = math.floor((float(n_s) - 500) / 10) * 10, math.ceil((float(n_n) + 500) / 10) * 10
    mid = math.floor((n0 + n1) / 20) * 10
    tiles = {"43RDQ": {"zone": zone, "ulx": e0, "uly": mid + 400, "ncols": (e1 - e0) // 10, "nrows": (mid + 400 - n0) // 10},
             "43SDR": {"zone": zone, "ulx": e0, "uly": n1, "ncols": (e1 - e0) // 10, "nrows": (n1 - (mid - 400)) // 10}}

    rng = np.random.default_rng(7)
    for d, day in enumerate(DAYS):
        for tile, geo in tiles.items():
            rows, cols = geo["nrows"], geo["ncols"]
            east = geo["ulx"] + (np.arange(cols) + 0.5) * 10
            north = geo["uly"] - (np.arange(rows) + 0.5) * 10
            ee, nn = np.meshgrid(east, north)
            field = (np.sin(ee / 230.0) + np.cos(nn / 170.0)) * 250
            red = 2200 + field + rng.normal(0, 60, ee.shape)
            green = 2100 + field * 0.8 + rng.normal(0, 60, ee.shape)
            blue = 1900 + field * 0.6 + rng.normal(0, 60, ee.shape)
            for k in kilns:
                ke, kn = K.utm_forward(k["lat"], k["lon"], zone)
                a = math.radians(k["bearing"])
                u = ((ee - ke) * math.sin(a) + (nn - kn) * math.cos(a))
                v = ((ee - ke) * math.cos(a) - (nn - kn) * math.sin(a))
                length, width = (110, 45) if k["kind"] == "FCBK" else (90, 60)
                inside = (np.abs(u) <= length / 2) & (np.abs(v) <= width / 2)
                red[inside], green[inside], blue[inside] = 5200, 2600, 1500
            if d == 1:  # a cloud over the second kiln on the middle day
                ke, kn = K.utm_forward(kilns[1]["lat"], kilns[1]["lon"], zone)  # kiln at (322, 322)
                cloud = np.hypot(ee - ke, nn - kn) < 150
                red[cloud], green[cloud], blue[cloud] = 9000, 9000, 9000
            if d == 2 and tile == "43SDR":  # a gap in one tile on the last day
                red[:, : cols // 3] = green[:, : cols // 3] = blue[:, : cols // 3] = 0
            bands = {b: np.clip(v, 0, 65535).astype(np.uint16) for b, v in (("B04", red), ("B03", green), ("B02", blue))}
            write_product(scenes, tile, day, geo, bands)

    comp = os.path.join(work, "composite")
    subprocess.run([sys.executable, os.path.join(HERE, "build_composite.py"), "--scenes", scenes,
                    "--district", district, "--out", comp], check=True)

    import cv2
    import detect_kilns as D

    def fake_model(batch):
        out = []
        for img in batch:  # BGR
            hot = ((img[..., 2] > 200) & (img[..., 0] < 110)).astype(np.uint8)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)
            polys_px, cls, conf = [], [], []
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] < 6:
                    continue
                ys, xs = np.nonzero(lab == i)
                pts = np.stack([xs, ys], axis=1).astype(np.float32) + 0.5
                (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
                box = cv2.boxPoints(((cx, cy), (w + 1, h + 1), ang))
                polys_px.append(box)
                cls.append(1 if max(w, h) / max(min(w, h), 1) > 1.6 else 2)
                conf.append(0.9)
            out.append((np.array(polys_px).reshape(-1, 4, 2), np.array(cls, int), np.array(conf)))
        return out

    rgb, g2, meta = D.load_composite(comp)
    found, stats = D.detect(rgb, g2, polys, fake_model, K.CLASS_NAMES, batch=64, conf=0.15)
    results = os.path.join(work, "results")
    D.write_outputs(found, stats, meta, results, report_conf=0.4)

    inside = [k for k in kilns if K.points_in_polygons(k["lon"], k["lat"], polys)[0]]
    problems = []
    for k in inside:
        d = [float(K.haversine_m(k["lat"], k["lon"], f["lat"], f["lon"])) for f in found]
        near = [x for x in d if x < 60]
        if len(near) != 1:
            problems.append(f"kiln at {k['lat']:.5f},{k['lon']:.5f} found {len(near)} times")
        elif near[0] > 20:
            problems.append(f"kiln at {k['lat']:.5f},{k['lon']:.5f} found {near[0]:.0f} m away")
        else:
            print(f"kiln {k['kind']:6s} found {near[0]:4.1f} m from where it was drawn")
    if len(found) != len(inside):
        problems.append(f"{len(found)} detections for {len(inside)} kilns")
    print(f"boxes before merging: {stats['boxes']}, kilns after: {len(found)}")

    # fake reference lists: all but one kiln, plus one that isn't there
    skdb = [{"type": "Feature", "properties": {"id": f"SKDB-{i}", "class": k["kind"], "lat": k["lat"], "lon": k["lon"]},
             "geometry": {"type": "Polygon", "coordinates": [[[k["lon"], k["lat"]], [k["lon"] + 1e-4, k["lat"]],
                                                              [k["lon"], k["lat"] + 1e-4], [k["lon"], k["lat"]]]]}}
            for i, k in enumerate(inside[:-1])]
    K.write_geojson(skdb, os.path.join(work, "skdb.geojson"))
    with open(os.path.join(work, "pk.csv"), "w") as f:
        f.write("id,lat,lon,type,state,schools1km,hosp1km,pop1km\n")
        for i, k in enumerate(inside):
            kind = {"Zigzag": "ZZ", "CFCBK": "FCBK"}.get(k["kind"], k["kind"])
            f.write(f"BKP-{i},{k['lat'] + 0.0003:.6f},{k['lon']:.6f},{kind},Punjab,0,0,100\n")
        f.write(f"BKP-99,{grid.lat_of(250):.6f},{grid.lon_of(450):.6f},FCBK,Punjab,0,0,100\n")
    subprocess.run([sys.executable, os.path.join(HERE, "compare_and_map.py"), "--results", results, "--composite", comp,
                    "--district", district, "--skdb", os.path.join(work, "skdb.geojson"), "--pk",
                    os.path.join(work, "pk.csv")], check=True, stdout=subprocess.DEVNULL)
    with open(os.path.join(results, "comparison.json")) as f:
        cmp = json.load(f)
    sk = cmp["references"]["SentinelKilnDB 2023-24"]
    pk = cmp["references"]["Pakistan IGP dataset"]
    if sk["matched"] != len(inside) - 1 or pk["matched"] != len(inside) or pk["kilns_in_district"] != len(inside) + 1:
        problems.append(f"comparison counts are off: {sk['matched']}, {pk['matched']}, {pk['kilns_in_district']}")
    # Google Earth files: every IGP kiln but the made-up one is detected, and every detection is listed
    subprocess.run([sys.executable, os.path.join(HERE, "export_kml.py"), "--results", results, "--district", district,
                    "--pk", os.path.join(work, "pk.csv")], check=True, stdout=subprocess.DEVNULL)
    import xml.etree.ElementTree as ET
    ns = "{http://www.opengis.net/kml/2.2}"
    with open(os.path.join(results, "kml_summary.json")) as f:
        ks = json.load(f)
    if (ks["igp_detected"], ks["igp_not_detected"], ks["detections_not_in_igp"]) != (len(inside), 1, 0):
        problems.append(f"KML counts are off: {ks}")
    for name, expect in (("igp_kilns.kml", len(inside) + 1), ("igp_not_detected.kml", 1),
                         ("detected_kilns.kml", ks["detections"]), ("kilns_vs_igp.kml", 2 * len(inside) + 1)):
        root = ET.parse(os.path.join(results, name)).getroot()
        n = sum(len(fd.findall(ns + "Placemark")) for fd in root.iter(ns + "Folder")) - 1   # minus the outline
        if n != expect:
            problems.append(f"{name} has {n} kilns, expected {expect}")
    # publishing: drop two kilns from the IGP list; the check by eye calls the detection of the first
    # a kiln and the second not a kiln, so the first comes back as the single addition
    with open(os.path.join(results, "kilns_all.geojson")) as f:
        det_feats = json.load(f)["features"]
    near = lambda k: min(det_feats, key=lambda ft: (ft["properties"]["lat"] - k["lat"]) ** 2  # noqa: E731
                         + (ft["properties"]["lon"] - k["lon"]) ** 2)["properties"]["id"]
    first, second = near(inside[0]), near(inside[1])
    os.makedirs(os.path.join(work, "data"), exist_ok=True)
    with open(os.path.join(work, "pk.csv")) as f:
        pk_lines = f.read().splitlines()
    with open(os.path.join(work, "data", "Brick_Kilns_IGP_PK-Main.csv"), "w") as f:
        f.write("\n".join([pk_lines[0]] + pk_lines[3:]) + "\n")
    repo = os.path.join(work, "repo")
    os.makedirs(repo, exist_ok=True)
    with open(os.path.join(repo, "README.md"), "w") as f:
        f.write("# test\n\n<!-- results:start -->\nplaceholder\n<!-- results:end -->\n\nend\n")
    with open(os.path.join(work, "checked.csv"), "w") as f:
        f.write(f"detection_id,verdict\n{first},kiln\n{second},not a kiln\n")
    subprocess.run([sys.executable, os.path.join(HERE, "publish_results.py"), "--repo", repo, "--work", work,
                    "--district", district, "--checked", os.path.join(work, "checked.csv")],
                   check=True, stdout=subprocess.DEVNULL)
    with open(os.path.join(repo, "results", "summary.json")) as f:
        ps = json.load(f)
    n_igp = len(inside) - 1                     # the IGP list kept all drawn kilns but two, plus the made-up one
    same = 0                                    # the made-up model guesses the type from the box's shape
    for k in inside[2:]:
        f = min(found, key=lambda f: (f["lat"] - k["lat"]) ** 2 + (f["lon"] - k["lon"]) ** 2)
        same += int(f["class"] == k["kind"])
    want = (n_igp, n_igp - 1, 1, 1, n_igp + 1, [], len(inside) - 2, same)
    got = (ps["igp_in_district"], ps["igp_found"], ps["additions_at_conf"], len(ps["not_kilns"]), ps["updated_list"],
           ps["detections_not_checked"], ps["type_checked"], ps["type_agrees"])
    if got != want:
        problems.append(f"publishing counts are off: {got}, expected {want}")
    if ps["by_threshold"] and ps["by_threshold"][0]["share_kilns"] != round((len(inside) - 1) / len(inside), 3):
        problems.append(f"share of detections that are kilns is off: {ps['by_threshold'][0]}")
    for name in ("results/lahore-kilns-updated.csv", "results/lahore-kilns-updated.kml", "results/additional-kilns.csv",
                 "results/additional-kilns.geojson", "results/additional-kilns-igp-format.csv", "results/not-kilns.csv",
                 "results/not-kilns.kml", "images/results-map.jpg", "images/confidence.png",
                 "images/additional-kilns.png", "images/not-kilns.png", "results/detections/kilns.csv"):
        if not os.path.isfile(os.path.join(repo, name)):
            problems.append(f"publishing did not write {name}")
    readme = open(os.path.join(repo, "README.md")).read()
    if "placeholder" in readme or "SPX-LHR-01" not in readme or not readme.rstrip().endswith("end"):
        problems.append("publishing did not fill the README's results section")
    for name in ("kilns.csv", "kilns.kml", "kilns.geojson", "kilns_map.html", "kilns_map.png", "review.html",
                 "comparison.md", "detections_compared.csv", "references_not_found.csv"):
        if not os.path.isfile(os.path.join(results, name)):
            problems.append(f"{name} was not written")

    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    if problems:
        print("\nSELF-TEST FAILED:\n  " + "\n  ".join(problems))
        raise SystemExit(1)
    print(f"\nSelf-test passed: {len(inside)} kilns found once each, merged across patches, compared, mapped, exported to KML and published.")


if __name__ == "__main__":
    main()
