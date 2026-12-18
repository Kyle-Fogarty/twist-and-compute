#!/usr/bin/env python3
"""Rebuild the 150-image evaluation set from Wikimedia Commons.

The images are not redistributed in this repository.  For every row of
``dataset/metadata.csv`` this script fetches a 1280 px Commons thumbnail of the
source file, crops the box stored in ``dataset/crops.csv`` (fractions of the
image size), resizes it to the published resolution and writes
``dataset/<class>/<name>.jpg``.

Rebuilt images are visually identical to the ones used in the paper but are
not byte-identical (JPEG encoding and resampling differ slightly), so metrics
from a fresh run can differ from the paper in the last digits.

Usage::

    python scripts/download_dataset.py              # writes into dataset/
    python scripts/download_dataset.py --out /path/to/dataset

Only the Python standard library and Pillow are required.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "twist-and-compute-dataset/1.0 (research reproduction script)"}
THUMB_WIDTH = 1280


def get(url: str, retries: int = 4) -> bytes:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as resp:
                return resp.read()
        except Exception as exc:  # network hiccups, 429s
            if attempt == retries - 1:
                raise
            wait = 5 * (attempt + 1)
            print(f"  retrying in {wait}s ({exc})", file=sys.stderr)
            time.sleep(wait)
    raise AssertionError("unreachable")


def image_info(titles: list[str]) -> dict[str, dict]:
    info: dict[str, dict] = {}
    for start in range(0, len(titles), 40):
        query = urllib.parse.urlencode({
            "action": "query", "format": "json", "prop": "imageinfo",
            "iiprop": "url|sha1", "iiurlwidth": THUMB_WIDTH,
            "titles": "|".join(titles[start:start + 40]),
        })
        data = json.loads(get(f"{API}?{query}"))
        normalised = {n["to"]: n["from"] for n in data["query"].get("normalized", [])}
        for page in data["query"]["pages"].values():
            entries = page.get("imageinfo") or [{}]
            info[normalised.get(page["title"], page["title"])] = entries[0]
        time.sleep(1)
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "dataset",
                        help="dataset directory (images are written to <out>/<class>/)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    crops = list(csv.DictReader((ROOT / "dataset" / "crops.csv").open(newline="", encoding="utf-8")))
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("metadata.csv", "crops.csv"):
        source = ROOT / "dataset" / name
        if source.resolve() != (args.out / name).resolve():
            shutil.copy2(source, args.out / name)

    todo = [row for row in crops if args.overwrite or not (args.out / row["filename"]).is_file()]
    print(f"{len(crops) - len(todo)} images already present, {len(todo)} to fetch")
    if not todo:
        return 0
    info = image_info([row["commons_title"] for row in todo])

    failed, changed = [], []
    for number, row in enumerate(todo, 1):
        dest = args.out / row["filename"]
        meta = info.get(row["commons_title"], {})
        if "thumburl" not in meta:
            print(f"[{number}/{len(todo)}] MISSING on Commons: {row['commons_title']}", file=sys.stderr)
            failed.append(row["filename"])
            continue
        if meta.get("sha1") != row["original_sha1"]:
            changed.append(row["filename"])
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(get(meta["thumburl"])))).convert("RGB")
        w, h = image.size
        # Sub-pixel crop box: resize() samples the region directly, avoiding rounding.
        box = (max(0.0, float(row["x0"]) * w), max(0.0, float(row["y0"]) * h),
               min(float(w), float(row["x1"]) * w), min(float(h), float(row["y1"]) * h))
        out_size = (int(row["out_width"]), int(row["out_height"]))
        crop = image.resize(out_size, Image.LANCZOS, box=box)
        dest.parent.mkdir(parents=True, exist_ok=True)
        crop.save(dest, quality=95)
        print(f"[{number}/{len(todo)}] {row['filename']}")
        time.sleep(0.5)

    if changed:
        print(f"\nwarning: {len(changed)} Commons file(s) were re-uploaded since the dataset was built; "
              f"the crop may no longer line up: {', '.join(changed)}", file=sys.stderr)
    if failed:
        print(f"\nerror: {len(failed)} image(s) could not be fetched: {', '.join(failed)}", file=sys.stderr)
        return 1
    print(f"\nwrote {len(todo)} images to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
