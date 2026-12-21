"""Measure repeating changes in local contrast using a folded Fourier transform."""

import argparse
import csv
import io
from pathlib import Path

import numpy as np
from PIL import Image

from extract import QUALITIES, render
from fetch import images

BLOCK = 16
FREQUENCIES = np.array(
    [
        (y, x)
        for y in range(BLOCK)
        for x in range(BLOCK)
        if (y, x) != (0, 0) and (y, x) <= ((-y) % BLOCK, (-x) % BLOCK)
    ]
)


def periodic_mask():
    # Horizontal, vertical and diagonal modes with periods of 2, 4, 8 or 16 pixels.
    k = np.minimum(FREQUENCIES, 16 - FREQUENCIES)
    keep = np.isin(k.max(axis=1), [1, 2, 4, 8]) & ((k.min(axis=1) == 0) | (k[:, 0] == k[:, 1]))
    return np.tile(keep, 3)


def folded(gray):
    # First differences along two axes and a mixed difference on the same 240 x 240 interior.
    a = gray.astype("float32")
    p = a[8:248, 8:248]
    right = a[8:248, 9:249]
    below = a[9:249, 8:248]
    edge = np.abs(np.stack([right - p, below - p, a[9:249, 9:249] - right - below + p]))
    # Exact DFT samples at multiples of 1/16 cycles per pixel.
    grid = edge.reshape(3, 15, 16, 15, 16).mean(axis=(1, 3), dtype=np.float64)
    mag = np.abs(np.fft.fft2(grid))
    rel = mag / np.maximum(mag[:, :1, :1], 1e-8)
    return np.log1p(1000 * rel[:, FREQUENCIES[:, 0], FREQUENCIES[:, 1]]).ravel()


def extract(cache):
    with (cache / "index.csv").open(encoding="utf8") as f:
        index = list(csv.DictReader(f))
    X = []
    for j, (member, raw) in enumerate(images(cache)):
        assert index[j]["member"] == member
        with Image.open(io.BytesIO(raw)) as loaded:
            im = loaded.convert("RGB")
        X.append([folded(render(im, q)) for q in QUALITIES])
        if (j + 1) % 800 == 0:
            print(j + 1, flush=True)
    X = np.array(X)
    print("Feature dimensions", X.shape)
    np.save(cache / "edges.npy", X, allow_pickle=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    extract(parser.parse_args().cache)
