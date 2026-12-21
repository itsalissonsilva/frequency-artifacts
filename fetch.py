"""Download only the selected ranges from Wang et al.'s public test archive."""

import argparse
import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from pathlib import Path
from zipfile import ZipFile

import requests


class Window(io.BytesIO):
    """Present a contiguous byte range at its original offset in a remote ZIP."""

    def __init__(self, data, start):
        super().__init__(data)
        self.start = start

    def tell(self):
        return self.start + super().tell()

    def seek(self, offset, whence=0):
        return self.start + super().seek(offset if whence else offset - self.start, whence)


REVISION = "f287cf3c3e92ca2e5451ce200bab8b6f5e0175b2"
SIZE = 20052866587
FILE = "CNN_synth_testset.zip"
URL = f"https://huggingface.co/datasets/sywang/CNNDetection/resolve/{REVISION}/{FILE}"
CATEGORIES = ("airplane", "bird", "boat", "bus", "cow", "dog", "cat", "horse")


def retrieve(path, start, stop):
    """Fetch [start, stop). Refuse full responses so we never download 20 GB."""
    if path.exists() and path.stat().st_size == stop - start:
        return path.read_bytes()
    for n in range(4):
        try:
            interval = f"{start}-{stop - 1}"
            with requests.get(
                URL, headers={"Range": "bytes=" + interval}, stream=True, timeout=(15, 90)
            ) as r:
                if (
                    r.status_code != 206
                    or r.headers.get("Content-Range") != f"bytes {interval}/{SIZE}"
                ):
                    raise OSError(f"Unexpected range response ({r.status_code})")
                raw = r.content
            if len(raw) != stop - start:
                raise OSError("Incomplete range")
            path.write_bytes(raw)
            return raw
        except requests.RequestException as error:
            reason = type(error).__name__
        except OSError as error:
            reason = str(error)
        time.sleep(2**n)
    raise OSError(f"{path.name}: {reason}")


def fetch(root, confirm=False, fresh=False):
    root.mkdir(exist_ok=True, parents=True)
    start = SIZE - 23500000
    directory = retrieve(root / (FILE + ".end"), start, SIZE)
    with ZipFile(Window(directory, start)) as z:
        records = sorted(z.infolist(), key=lambda i: i.header_offset)
    categories = ("bicycle", "chair") if confirm else CATEGORIES
    groups = [f"progan/{c}/{label}/" for c in categories for label in ("0_real", "1_fake")]
    if fresh:
        groups = [
            f"progan/{c}/{label}/"
            for c in ("car", "sheep", "sofa", "train")
            for label in ("0_real", "1_fake")
        ]
    elif not confirm:
        groups.extend(["stylegan/cat/1_fake/", "stylegan2/cat/1_fake/", "stylegan2/horse/1_fake/"])

    def get_group(prefix):
        # Use archive order, never a ranking by detector score or image appearance.
        ids = [
            j
            for j, entry in enumerate(records)
            if entry.filename.startswith(prefix) and entry.filename.endswith(".png")
        ][:200]
        if len(ids) != 200:
            raise ValueError(prefix)
        lo, hi = records[ids[0]].header_offset, records[ids[-1] + 1].header_offset
        if not 0 < hi - lo < 60_000_000:
            raise ValueError("Unexpected shard size")
        name = prefix.strip("/").replace("/", "-") + ".bin"
        raw = retrieve(root / name, lo, hi)
        data = []
        # ZIP headers retain their original offsets. Read selected members only.
        with copy(index) as z:
            z.fp = Window(raw, lo)
            for j in ids:
                member = records[j].filename
                img = z.read(member)
                if not img.startswith(b"\x89PNG\r\n\x1a\n"):
                    raise ValueError(member)
                data.append({"member": member, "sha256": hashlib.sha256(img).hexdigest()})
        print(name, len(data), len(raw), flush=True)
        return {"name": name, "start": lo, "stop": hi, "images": data}

    with ZipFile(Window(directory, start)) as index, ThreadPoolExecutor(3) as pool:
        groups = list(pool.map(get_group, groups))
    filename = "fresh.json" if fresh else "confirm.json" if confirm else "ranges.json"
    (root / filename).write_text(json.dumps(groups, indent=2), encoding="utf8")


def images(root, filename="ranges.json"):
    directory = (root / (FILE + ".end")).read_bytes()
    with ZipFile(Window(directory, SIZE - len(directory))) as z:
        for group in json.loads((root / filename).read_text(encoding="utf8")):
            raw = (root / group["name"]).read_bytes()
            z.fp = Window(raw, group["start"])
            for row in group["images"]:
                png = z.read(row["member"])
                if hashlib.sha256(png).hexdigest() != row["sha256"]:
                    raise ValueError(row["member"])
                yield row["member"], png


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--confirm", action="store_true", help="Separate bicycle and chair check")
    group.add_argument(
        "--fresh", action="store_true", help="Blind car, sheep, sofa and train check"
    )
    args = parser.parse_args()
    fetch(args.cache, args.confirm, args.fresh)
