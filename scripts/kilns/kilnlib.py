"""Shared helpers for the Lahore brick-kiln pilot.

Projections, the output grid, the district outline, SentinelKilnDB's patch stretch,
polygon merging and file writers. Needs only numpy, Pillow and OpenCV.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from glob import glob
from xml.sax.saxutils import escape

import numpy as np

# SentinelKilnDB's images come from Google Earth Engine at scale=10 in EPSG:4326:
# 10 m at the equator, the same number of degrees on both axes.
EQUATOR_M_PER_DEG = 2 * math.pi * 6378137.0 / 360.0
RES_DEG = 10.0 / EQUATOR_M_PER_DEG
PATCH = 128
OVERLAP = 30
STRIDE = PATCH - OVERLAP
CLASS_NAMES = {0: "CFCBK", 1: "FCBK", 2: "Zigzag"}
NAME_TO_ID = {v.lower(): k for k, v in CLASS_NAMES.items()}

# WGS84 and UTM (northern hemisphere)
_A = 6378137.0
_F = 1 / 298.257223563
_K0 = 0.9996
_E2 = _F * (2 - _F)
_EP2 = _E2 / (1 - _E2)


def utm_forward(lat, lon, zone: int):
    """Latitude and longitude in degrees to UTM easting and northing in metres (north)."""
    phi = np.radians(np.asarray(lat, dtype=np.float64))
    lam = np.radians(np.asarray(lon, dtype=np.float64))
    lam0 = math.radians((zone - 1) * 6 - 180 + 3)
    sinp, cosp, tanp = np.sin(phi), np.cos(phi), np.tan(phi)
    n = _A / np.sqrt(1 - _E2 * sinp**2)
    t = tanp**2
    c = _EP2 * cosp**2
    a = cosp * (lam - lam0)
    m = _A * (
        (1 - _E2 / 4 - 3 * _E2**2 / 64 - 5 * _E2**3 / 256) * phi
        - (3 * _E2 / 8 + 3 * _E2**2 / 32 + 45 * _E2**3 / 1024) * np.sin(2 * phi)
        + (15 * _E2**2 / 256 + 45 * _E2**3 / 1024) * np.sin(4 * phi)
        - (35 * _E2**3 / 3072) * np.sin(6 * phi)
    )
    easting = _K0 * n * (a + (1 - t + c) * a**3 / 6 + (5 - 18 * t + t**2 + 72 * c - 58 * _EP2) * a**5 / 120) + 500000.0
    northing = _K0 * (
        m
        + n * tanp * (a**2 / 2 + (5 - t + 9 * c + 4 * c**2) * a**4 / 24 + (61 - 58 * t + t**2 + 600 * c - 330 * _EP2) * a**6 / 720)
    )
    return easting, northing


def utm_inverse(easting, northing, zone: int):
    """UTM easting and northing in metres (north) to latitude and longitude in degrees."""
    x = np.asarray(easting, dtype=np.float64) - 500000.0
    m = np.asarray(northing, dtype=np.float64) / _K0
    mu = m / (_A * (1 - _E2 / 4 - 3 * _E2**2 / 64 - 5 * _E2**3 / 256))
    e1 = (1 - math.sqrt(1 - _E2)) / (1 + math.sqrt(1 - _E2))
    phi1 = (
        mu
        + (3 * e1 / 2 - 27 * e1**3 / 32) * np.sin(2 * mu)
        + (21 * e1**2 / 16 - 55 * e1**4 / 32) * np.sin(4 * mu)
        + (151 * e1**3 / 96) * np.sin(6 * mu)
        + (1097 * e1**4 / 512) * np.sin(8 * mu)
    )
    s1, c1, t1 = np.sin(phi1), np.cos(phi1), np.tan(phi1)
    n1 = _A / np.sqrt(1 - _E2 * s1**2)
    tt = t1**2
    cc = _EP2 * c1**2
    r1 = _A * (1 - _E2) / (1 - _E2 * s1**2) ** 1.5
    d = x / (n1 * _K0)
    lat = phi1 - (n1 * t1 / r1) * (
        d**2 / 2
        - (5 + 3 * tt + 10 * cc - 4 * cc**2 - 9 * _EP2) * d**4 / 24
        + (61 + 90 * tt + 298 * cc + 45 * tt**2 - 252 * _EP2 - 3 * cc**2) * d**6 / 720
    )
    lam0 = math.radians((zone - 1) * 6 - 180 + 3)
    lon = lam0 + (d - (1 + 2 * tt + cc) * d**3 / 6 + (5 - 2 * cc + 28 * tt - 3 * cc**2 + 8 * _EP2 + 24 * tt**2) * d**5 / 120) / c1
    return np.degrees(lat), np.degrees(lon)


def metres_per_degree(lat: float) -> tuple[float, float]:
    """Metres per degree of longitude and of latitude at a latitude."""
    phi = math.radians(lat)
    m_lat = 111132.954 - 559.822 * math.cos(2 * phi) + 1.175 * math.cos(4 * phi)
    m_lon = 111412.84 * math.cos(phi) - 93.5 * math.cos(3 * phi) + 0.118 * math.cos(5 * phi)
    return m_lon, m_lat


def to_local_m(lon, lat, lon_ref: float, lat_ref: float):
    """Longitude and latitude to metres east and north of a reference point."""
    kx, ky = metres_per_degree(lat_ref)
    return (np.asarray(lon) - lon_ref) * kx, (np.asarray(lat) - lat_ref) * ky


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    h = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(h))


@dataclass
class Grid:
    """A north-up longitude-latitude grid. lon0 and lat0 are the outer corner of pixel (0, 0)."""

    lon0: float
    lat0: float
    res: float
    width: int
    height: int

    @classmethod
    def around(cls, west, south, east, north, margin_deg=0.012, res=RES_DEG) -> "Grid":
        lon0 = west - margin_deg
        lat0 = north + margin_deg
        width = int(math.ceil((east + margin_deg - lon0) / res))
        height = int(math.ceil((lat0 - (south - margin_deg)) / res))
        return cls(lon0, lat0, res, width, height)

    def lon_of(self, x):
        return self.lon0 + np.asarray(x, dtype=np.float64) * self.res

    def lat_of(self, y):
        return self.lat0 - np.asarray(y, dtype=np.float64) * self.res

    def x_of(self, lon):
        return (np.asarray(lon, dtype=np.float64) - self.lon0) / self.res

    def y_of(self, lat):
        return (self.lat0 - np.asarray(lat, dtype=np.float64)) / self.res

    def bounds(self):
        return self.lon0, self.lat0 - self.height * self.res, self.lon0 + self.width * self.res, self.lat0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d) -> "Grid":
        return cls(float(d["lon0"]), float(d["lat0"]), float(d["res"]), int(d["width"]), int(d["height"]))


# ---------------------------------------------------------------- district outline


def load_polygons(path: str):
    """Polygons of a GeoJSON file: a list of polygons, each a list of rings of [lon, lat]."""
    with open(path, encoding="utf-8") as f:
        gj = json.load(f)
    if gj.get("type") == "FeatureCollection":
        geoms = [feat["geometry"] for feat in gj["features"]]
    elif gj.get("type") == "Feature":
        geoms = [gj["geometry"]]
    else:
        geoms = [gj]
    polys = []
    for g in geoms:
        if g["type"] == "Polygon":
            polys.append(g["coordinates"])
        elif g["type"] == "MultiPolygon":
            polys.extend(g["coordinates"])
    if not polys:
        raise SystemExit(f"{path} holds no polygon")
    return polys


def polygons_bounds(polys):
    pts = np.array([p for poly in polys for ring in poly for p in ring], dtype=np.float64)
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def points_in_polygons(lon, lat, polys):
    """True for points inside any polygon (even-odd rule within each polygon, so holes work)."""
    lon = np.atleast_1d(np.asarray(lon, dtype=np.float64))
    lat = np.atleast_1d(np.asarray(lat, dtype=np.float64))
    inside_any = np.zeros(lon.shape, dtype=bool)
    for poly in polys:
        inside = np.zeros(lon.shape, dtype=bool)
        for ring in poly:
            r = np.asarray(ring, dtype=np.float64)
            x1, y1 = r[:-1, 0], r[:-1, 1]
            x2, y2 = r[1:, 0], r[1:, 1]
            for a, b, c, d in zip(x1, y1, x2, y2):
                crosses = (b > lat) != (d > lat)
                with np.errstate(divide="ignore", invalid="ignore"):
                    xint = (c - a) * (lat - b) / (d - b) + a
                inside ^= crosses & (lon < xint)
        inside_any |= inside
    return inside_any


def distance_to_outline_m(lon, lat, polys):
    """Distance in metres from each point to the nearest polygon edge."""
    lon = np.atleast_1d(np.asarray(lon, dtype=np.float64))
    lat = np.atleast_1d(np.asarray(lat, dtype=np.float64))
    w, s, e, n = polygons_bounds(polys)
    lon_ref, lat_ref = (w + e) / 2, (s + n) / 2
    px, py = to_local_m(lon, lat, lon_ref, lat_ref)
    best = np.full(lon.shape, np.inf)
    for poly in polys:
        for ring in poly:
            r = np.asarray(ring, dtype=np.float64)
            rx, ry = to_local_m(r[:, 0], r[:, 1], lon_ref, lat_ref)
            for i in range(len(r) - 1):
                ax, ay, bx, by = rx[i], ry[i], rx[i + 1], ry[i + 1]
                dx, dy = bx - ax, by - ay
                seg2 = dx * dx + dy * dy
                t = np.clip(((px - ax) * dx + (py - ay) * dy) / seg2, 0, 1) if seg2 > 0 else np.zeros_like(px)
                d = np.hypot(px - (ax + t * dx), py - (ay + t * dy))
                best = np.minimum(best, d)
    return best


def rasterize_polygons(polys, grid: Grid) -> np.ndarray:
    """A uint8 mask on the grid: 1 inside the polygons, 0 outside."""
    from PIL import Image, ImageDraw

    img = Image.new("L", (grid.width, grid.height), 0)
    draw = ImageDraw.Draw(img)
    for poly in polys:
        for k, ring in enumerate(poly):
            r = np.asarray(ring, dtype=np.float64)
            xy = list(zip(grid.x_of(r[:, 0]).tolist(), grid.y_of(r[:, 1]).tolist()))
            draw.polygon(xy, fill=1 if k == 0 else 0)
    return np.asarray(img, dtype=np.uint8)


# ---------------------------------------------------------------- patches


def patch_origins(size: int, patch: int = PATCH, stride: int = STRIDE):
    """Top or left offsets of patches along one axis, as SentinelKilnDB's tile_processing.py lays them."""
    if size <= patch:
        return [0]
    starts = list(range(0, size - patch + 1, stride))
    if starts[-1] + patch < size:
        starts.append(size - patch)
    return starts


def normalize_patch(patch: np.ndarray) -> np.ndarray:
    """SentinelKilnDB's per-patch, per-band min-max stretch to 8 bits (data_scripts/tile_processing.py)."""
    p = patch.astype(np.float64)
    out = np.empty(p.shape, dtype=np.uint8)
    for b in range(p.shape[2]):
        band = p[..., b]
        lo, hi = band.min(), band.max()
        out[..., b] = ((band - lo) / (hi - lo + 1e-5) * 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------- polygons


def _hull(poly_m):
    import cv2

    return cv2.convexHull(np.asarray(poly_m, dtype=np.float32).reshape(-1, 1, 2))


def polygon_overlap(p, q):
    """Intersection over union and intersection over the smaller area of two convex polygons (metres)."""
    import cv2

    hp, hq = _hull(p), _hull(q)
    inter, _ = cv2.intersectConvexConvex(hp, hq)
    if inter <= 0:
        return 0.0, 0.0
    ap, aq = abs(cv2.contourArea(hp)), abs(cv2.contourArea(hq))
    return inter / max(ap + aq - inter, 1e-9), inter / max(min(ap, aq), 1e-9)


def greedy_merge(polys_m: np.ndarray, scores, iou_thr=0.2, contain_thr=0.6, cell=250.0):
    """Non-maximum suppression across overlapping patches.

    polys_m: (n, 4, 2) corners in metres. Returns the kept indices, highest score first, and for
    every detection the index of the kept detection that absorbed it.
    """
    import cv2

    n = len(scores)
    owner = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return [], owner
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores, kind="stable")
    hulls = [_hull(p) for p in polys_m]
    areas = [abs(cv2.contourArea(h)) for h in hulls]
    cx = polys_m[:, :, 0].mean(axis=1)
    cy = polys_m[:, :, 1].mean(axis=1)
    buckets = defaultdict(list)
    keep = []
    for i in order:
        gx, gy = int(math.floor(cx[i] / cell)), int(math.floor(cy[i] / cell))
        absorbed_by = -1
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in buckets.get((gx + dx, gy + dy), ()):
                    inter, _ = cv2.intersectConvexConvex(hulls[i], hulls[j])
                    if inter <= 0:
                        continue
                    iou = inter / max(areas[i] + areas[j] - inter, 1e-9)
                    contain = inter / max(min(areas[i], areas[j]), 1e-9)
                    if iou > iou_thr or contain > contain_thr:
                        absorbed_by = j
                        break
                if absorbed_by >= 0:
                    break
            if absorbed_by >= 0:
                break
        if absorbed_by < 0:
            keep.append(int(i))
            owner[i] = i
            buckets[(gx, gy)].append(int(i))
        else:
            owner[i] = owner[absorbed_by]
    return keep, owner


def obb_shape(poly_m):
    """Length and width in metres and the long axis's bearing from north (0-180 degrees)."""
    p = np.asarray(poly_m, dtype=np.float64)
    e1 = p[1] - p[0]
    e2 = p[2] - p[1]
    l1, l2 = float(np.hypot(*e1)), float(np.hypot(*e2))
    long_edge = e1 if l1 >= l2 else e2
    bearing = math.degrees(math.atan2(long_edge[0], long_edge[1])) % 180.0
    return max(l1, l2), min(l1, l2), bearing


# ---------------------------------------------------------------- Sentinel-2 products


def safe_info(safe_dir: str):
    """Tile, sensing day and file paths of one unpacked L2A product folder."""
    name = os.path.basename(os.path.normpath(safe_dir))
    m = re.match(r"(S2[A-D])_MSIL2A_(\d{8})T\d{6}_N\d{4}_R(\d{3})_T(\d{2}[A-Z]{3})_", name)
    if not m:
        raise ValueError(f"not a Sentinel-2 L2A product name: {name}")
    mtd = glob(os.path.join(safe_dir, "GRANULE", "*", "MTD_TL.xml"))
    if not mtd:
        raise ValueError(f"{name}: no GRANULE/*/MTD_TL.xml")
    bands = {}
    for band in ("B02", "B03", "B04"):
        found = glob(os.path.join(safe_dir, "GRANULE", "*", "IMG_DATA", "R10m", f"*_{band}_10m.jp2"))
        if not found:
            raise ValueError(f"{name}: no {band} 10 m band")
        bands[band] = found[0]
    day = f"{m.group(2)[:4]}-{m.group(2)[4:6]}-{m.group(2)[6:]}"
    return {"name": name, "satellite": m.group(1), "orbit": int(m.group(3)), "tile": m.group(4),
            "day": day, "mtd_tl": mtd[0], "bands": bands}


def tile_geocoding(mtd_tl_path: str):
    """UTM zone, upper-left corner and size of the 10 m grid, from MTD_TL.xml."""
    with open(mtd_tl_path, encoding="utf-8") as f:
        xml = f.read()
    code = re.search(r"<HORIZONTAL_CS_CODE>\s*EPSG:(\d+)\s*</HORIZONTAL_CS_CODE>", xml)
    if not code:
        raise ValueError(f"{mtd_tl_path}: no HORIZONTAL_CS_CODE")
    epsg = int(code.group(1))
    if not 32601 <= epsg <= 32660:
        raise ValueError(f"{mtd_tl_path}: EPSG:{epsg} is not a northern UTM zone")
    size = re.search(r'<Size resolution="10">\s*<NROWS>(\d+)</NROWS>\s*<NCOLS>(\d+)</NCOLS>', xml)
    pos = re.search(r'<Geoposition resolution="10">\s*<ULX>([-\d.]+)</ULX>\s*<ULY>([-\d.]+)</ULY>', xml)
    if not size or not pos:
        raise ValueError(f"{mtd_tl_path}: no 10 m Size or Geoposition")
    return {"zone": epsg - 32600, "ulx": float(pos.group(1)), "uly": float(pos.group(2)),
            "nrows": int(size.group(1)), "ncols": int(size.group(2))}


def read_jp2(path: str) -> np.ndarray:
    """A 16-bit JPEG 2000 band as a 2-D uint16 array (OpenCV first, Pillow if OpenCV can't)."""
    arr = None
    try:
        import cv2

        arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    except Exception:  # noqa: BLE001 - fall back to Pillow
        arr = None
    if arr is None:
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as im:
            arr = np.asarray(im)
    if arr.ndim != 2:
        raise ValueError(f"{path}: expected one band, got shape {arr.shape}")
    return arr.astype(np.uint16, copy=False)


# ---------------------------------------------------------------- writers


def write_geojson(features, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f)


def write_csv(rows, path, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


KML_COLOURS = {"FCBK": "ff1f6bff", "Zigzag": "ff4fd16b", "CFCBK": "ffd04cc8"}  # aabbggrr


def write_kml(features, path, title):
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>',
           f"<name>{escape(title)}</name>"]
    for cls, colour in KML_COLOURS.items():
        out.append(f'<Style id="{cls}"><LineStyle><color>{colour}</color><width>2</width></LineStyle>'
                   f"<PolyStyle><color>33{colour[2:]}</color></PolyStyle></Style>")
    for feat in features:
        p = feat["properties"]
        ring = feat["geometry"]["coordinates"][0]
        coords = " ".join(f"{x:.7f},{y:.7f},0" for x, y in ring)
        desc = (f"Class: {p['class']}<br/>Confidence: {p['confidence']:.2f}<br/>"
                f"Size: {p['length_m']:.0f} x {p['width_m']:.0f} m<br/>"
                f"Centre: {p['lat']:.5f}, {p['lon']:.5f}")
        out.append(f"<Placemark><name>{escape(p['id'])} {escape(p['class'])}</name>"
                   f"<description><![CDATA[{desc}]]></description><styleUrl>#{escape(p['class'])}</styleUrl>"
                   f"<Polygon><outerBoundaryIs><LinearRing><coordinates>{coords}</coordinates>"
                   "</LinearRing></outerBoundaryIs></Polygon></Placemark>")
    out.append("</Document></kml>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


WGS84_PRJ = ('GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
             'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]')


def write_world_file(image_path: str, grid: Grid, scale: float = 1.0):
    """A world file and .prj beside an image of the grid (scale > 1 for a reduced copy)."""
    base, ext = os.path.splitext(image_path)
    wext = {".jpg": ".jgw", ".jpeg": ".jgw", ".png": ".pgw", ".tif": ".tfw"}.get(ext.lower(), ".wld")
    res = grid.res * scale
    with open(base + wext, "w", encoding="utf-8") as f:
        f.write(f"{res:.12f}\n0\n0\n{-res:.12f}\n{grid.lon0 + res / 2:.12f}\n{grid.lat0 - res / 2:.12f}\n")
    with open(base + ".prj", "w", encoding="utf-8") as f:
        f.write(WGS84_PRJ)


def google_maps_link(lat: float, lon: float) -> str:
    return f"https://www.google.com/maps/@{lat:.6f},{lon:.6f},400m/data=!3m1!1e3"


def kiln_type(raw) -> str:
    """A kiln list's own word for the kiln type, as the model's class name: FCBK, Zigzag or CFCBK.

    The IGP list writes zigzag kilns as "ZZ"; other lists write "Zig-zag", "zigzag" or "Fixed chimney".
    """
    text = str(raw).strip()
    low = text.lower()
    if low == "zz" or "zig" in low:
        return "Zigzag"
    if low.startswith("cfcb") or "circular" in low:
        return "CFCBK"
    if "fcb" in low or "fixed chimney" in low:
        return "FCBK"
    return text
