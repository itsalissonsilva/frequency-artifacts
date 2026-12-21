"""Recode the same RGB originals at fixed JPEG qualities, without changing splits."""

import argparse
import csv
import io
from pathlib import Path

import numpy as np
from PIL import Image

from fetch import images
from paths import RESULTS
from spectral import spectral_image


def recode(cache, split):
    if split == "study":
        with (RESULTS / "predictions.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))[:2400]
        assert all(row["split"] in ("train", "validation", "test") for row in rows)
        names = [row["member"] for row in rows]
        manifest = "ranges.json"
    elif split == "fresh":
        with (cache / "vit-fresh/index.csv").open(encoding="utf8") as f:
            names = [row[0] for row in csv.reader(f)]
        manifest = "fresh.json"
    dest = cache / f"vit-{split}"
    for q in (90, 70, 50):
        out = np.lib.format.open_memmap(
            dest / f"jpeg{q}.npy", mode="w+", dtype="float32", shape=(len(names), 33, 16, 16)
        )
        for j, (name, png) in enumerate(images(cache, manifest)):
            if j >= len(names):
                break
            assert names[j] == name
            with Image.open(io.BytesIO(png)) as src:
                buf = io.BytesIO()
                src.convert("RGB").save(
                    buf, format="JPEG", quality=q, subsampling=2, optimize=False
                )
            buf.seek(0)
            with Image.open(buf) as jpg:
                out[j] = spectral_image(np.asarray(jpg.convert("RGB")))
        out.flush()
        print(split, q, len(names), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("split", nargs="+", choices=["study", "fresh"])
    args = parser.parse_args()
    for s in args.split:
        recode(args.cache, s)
