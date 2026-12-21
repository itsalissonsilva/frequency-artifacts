"""Spectral maps for a compact ViT. The network sees no filenames or RGB pixels."""

import argparse
import csv
import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn, fft2

from fetch import images
from paths import RESULTS


def spectral_image(rgb):
    """Return 33 float channels on a 16 x 16 lattice."""
    r, g, b = np.moveaxis(rgb.astype(np.float32), -1, 0)
    planes = np.stack([0.299 * r + 0.587 * g + 0.114 * b, r - g, b - g])
    mid = planes[:, 8:248, 8:248]
    right = planes[:, 8:248, 9:249]
    below = planes[:, 9:249, 8:248]
    edges = np.abs(
        np.concatenate([right - mid, below - mid, planes[:, 9:249, 9:249] - right - below + mid])
    )
    # Each location averages a particular row and column modulo 16.
    grid = edges.reshape(9, 15, 16, 15, 16).mean(axis=(1, 3))
    z = fft2(grid)
    z /= np.maximum(z[:, :1, :1].real, 1e-6)
    z[:, 0, 0] = 0
    amp = np.log1p(1000 * np.abs(z))
    # Encode phase continuously, with less weight on very weak components.
    polar = z * (amp / np.maximum(np.abs(z), 1e-7))
    # Across 256 non-overlapping patches preserve the DCT coefficient positions.
    blocks = planes.reshape(3, 16, 16, 16, 16).transpose(0, 1, 3, 2, 4)
    coef = np.abs(dctn(blocks, axes=(-2, -1), norm="ortho", workers=1))
    coef[:, :, :, 0, 0] = 0
    power = np.log1p(coef).mean(axis=(1, 2))
    mean = np.log1p(coef.mean(axis=(1, 2)))
    return np.concatenate([amp, polar.real, polar.imag, power, mean]).astype("float32")


def extract(cache, split):
    manifest = {"study": "ranges.json", "confirmation": "confirm.json", "fresh": "fresh.json"}[
        split
    ]
    indexes = {"study": "predictions.csv", "confirmation": "confirmation.csv"}
    if split in indexes:
        with (RESULTS / indexes[split]).open(encoding="utf8") as f:
            paths = [row["member"] for row in csv.DictReader(f)]
    else:
        paths = None
    out = cache / f"vit-{split}"
    out.mkdir(exist_ok=True)
    rows = []
    count = {"study": 3800, "confirmation": 800, "fresh": 1600}[split]
    dest = np.lib.format.open_memmap(
        out / "maps.npy", mode="w+", dtype=np.float32, shape=(count, 33, 16, 16)
    )
    for j, (name, png) in enumerate(images(cache, manifest)):
        if paths is not None and paths[j] != name:
            raise ValueError(name)
        with Image.open(io.BytesIO(png)) as im:
            assert im.size == (256, 256)
            rgb = im.convert("RGB")
        digest = hashlib.sha256(rgb.convert("L").tobytes()).hexdigest()
        dest[j] = spectral_image(np.asarray(rgb))
        rows.append([name, digest])
        if (j + 1) % 400 == 0:
            print(split, j + 1, flush=True)
    assert len(rows) == count
    dest.flush()
    with (out / "index.csv").open("w", newline="", encoding="utf8") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("split", nargs="+", choices=["study", "confirmation", "fresh"])
    args = parser.parse_args()
    for name in args.split:
        extract(args.cache, name)
