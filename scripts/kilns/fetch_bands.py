#!/usr/bin/env python3
"""Download the red, green and blue 10 m bands of Sentinel-2 L2A tiles on chosen days.

    fetch_bands.py OUT_DIR --tiles 43RDQ 43SDR --dates 2026-10-18 2026-10-28 [--list]

The files come from the public Sentinel-2 archive on Google Cloud Storage, which needs no
account, the same archive NVIDIA GeoNeMo's fetch-scenes.py reads. Only B02, B03, B04 at 10 m
and the two metadata files are fetched: about 300 MB per tile and day instead of 600 MB.
A product is skipped when more than --max-nodata percent of the tile is uncovered (the edge
of a satellite's swath) or more than --max-cloud percent is cloud. A file that is already
complete is not fetched again, so a stopped run can simply be started again.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET = "gcp-public-data-sentinel-2"
LIST_URL = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
FILE_URL = f"https://storage.googleapis.com/{BUCKET}/"
BANDS = ("B02", "B03", "B04")


def get(url: str, **query: str) -> bytes:
    if query:
        url += "?" + urllib.parse.urlencode(query)
    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 - fixed https host
        return response.read()


def listing(prefix: str, delimiter: str | None = None):
    items, prefixes, token = [], [], ""
    while True:
        query = {"prefix": prefix, "maxResults": "1000", "pageToken": token}
        if delimiter:
            query["delimiter"] = delimiter
        page = json.loads(get(LIST_URL, **query))
        items += page.get("items", [])
        prefixes += page.get("prefixes", [])
        token = page.get("nextPageToken", "")
        if not token:
            return items, prefixes


def products(tile: str, day: dt.date) -> list[str]:
    """Product prefixes of a tile sensed on a day, the newest processing of each datatake."""
    root = f"L2/tiles/{int(tile[:2])}/{tile[2]}/{tile[3:]}/"
    latest: dict[str, str] = {}
    for satellite in ("S2A", "S2B", "S2C", "S2D"):
        for prefix in listing(f"{root}{satellite}_MSIL2A_{day:%Y%m%d}", "/")[1]:
            name = prefix.rstrip("/").rsplit("/", 1)[-1]
            key = "_".join(name.split("_")[:3] + name.split("_")[4:6])  # without baseline and processing time
            latest[key] = max(latest.get(key, ""), prefix)
    return sorted(latest.values())


def metadata_value(xml: str, tag: str) -> float:
    found = re.search(rf"<{tag}>([^<]+)<", xml)
    return float(found.group(1)) if found else 100.0


def wanted(relative: str) -> bool:
    if relative == "MTD_MSIL2A.xml":
        return True
    if relative.startswith("GRANULE/") and relative.endswith("/MTD_TL.xml"):
        return True
    return "/IMG_DATA/R10m/" in relative and relative.endswith(tuple(f"_{b}_10m.jp2" for b in BANDS))


def download(item: dict, target: Path) -> int:
    size = int(item["size"])
    if target.is_file() and target.stat().st_size == size:
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    url = FILE_URL + urllib.parse.quote(item["name"])
    with urllib.request.urlopen(url, timeout=300) as response, open(partial, "wb") as out:  # noqa: S310
        shutil.copyfileobj(response, out, 1 << 20)
    if partial.stat().st_size != size:
        raise SystemExit(f"incomplete download: {item['name']}")
    partial.replace(target)
    return size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--tiles", nargs="+", required=True, help="Sentinel-2 tiles, such as 43RDQ")
    parser.add_argument("--dates", nargs="+", required=True, type=dt.date.fromisoformat)
    parser.add_argument("--max-cloud", type=float, default=1.0)
    parser.add_argument("--max-nodata", type=float, default=10.0)
    parser.add_argument("--list", action="store_true", help="list the products without downloading")
    args = parser.parse_args()
    for tile in args.tiles:
        if not re.fullmatch(r"\d{2}[C-X][A-Z]{2}", tile):
            parser.error(f"not a Sentinel-2 tile: {tile}")

    chosen = []
    for day in args.dates:
        for tile in args.tiles:
            candidates = []
            for prefix in products(tile, day):
                name = prefix.rstrip("/").rsplit("/", 1)[-1]
                xml = get(FILE_URL + prefix + "MTD_MSIL2A.xml").decode()
                cloud = metadata_value(xml, "Cloud_Coverage_Assessment")
                nodata = metadata_value(xml, "NODATA_PIXEL_PERCENTAGE")
                ok = cloud <= args.max_cloud and nodata <= args.max_nodata
                print(f"{'ok  ' if ok else 'skip'}  {name}  cloud {cloud:.2f}%  uncovered {nodata:.1f}%")
                if ok:
                    candidates.append((nodata, cloud, prefix))
            if candidates:
                chosen.append(min(candidates)[2])
            else:
                print(f"!!    no usable {tile} product on {day}: change the dates in lahore.env", file=sys.stderr)
    if args.list or not chosen:
        print(f"{len(chosen)} products would be fetched")
        if not chosen:
            raise SystemExit(1)
        return

    for prefix in chosen:
        name = prefix.rstrip("/").rsplit("/", 1)[-1]
        items = [i for i in listing(prefix)[0] if wanted(i["name"][len(prefix):])]
        targets = [args.out_dir / name / i["name"][len(prefix):] for i in items]
        with ThreadPoolExecutor(max_workers=4) as pool:
            fetched = sum(pool.map(download, items, targets))
        print(f"{name}: {len(items)} files, {fetched / 1e6:.0f} MB fetched", file=sys.stderr)
    print(f"{len(chosen)} products in {args.out_dir}")


if __name__ == "__main__":
    main()
