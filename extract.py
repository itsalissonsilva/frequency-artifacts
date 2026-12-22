"""Compute log-amplitude profiles on original PNGs and matched JPEG copies."""

import argparse
import csv
import hashlib
import io
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import fft2, fftshift

from fetch import images

N = 256
WINDOW = np.outer(np.hanning(N), np.hanning(N)).astype("float32")
V, U = np.mgrid[-128:128, -128:128]
R = np.floor(np.hypot(U, V)).astype("int32")
COUNT = np.bincount(R.ravel())
QUALITIES = (0, 90, 70, 50)
COLUMNS = ["member", "category", "source", "label", "split", "pixel_sha256"]


def spectrum(gray):
    x = gray.astype(np.float32)
    x -= x.mean()
    return np.log(np.maximum(1e-6, np.abs(fftshift(fft2(x * WINDOW)))))


def features(gray):
    s = spectrum(gray)
    average = np.bincount(R.ravel(), weights=s.ravel()) / COUNT
    profile = average[1:128]
    # Each band covers [r, r+1). Remove a common log-amplitude offset.
    profile = profile - profile.mean()
    # Preserve directional detail by pooling the deviation from each ring's mean.
    residual = s - average[R]
    tiles = residual.reshape(16, 16, 16, 16).mean(axis=(1, 3)).ravel()
    return np.r_[profile, tiles], s


def render(image, quality):
    if not quality:
        return np.asarray(image.convert("L"))
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=quality, subsampling=2, optimize=False)
    buf.seek(0)
    with Image.open(buf) as jpg:
        return np.asarray(jpg.convert("RGB").convert("L"))


def assign_splits(rows):
    """Assign each original to a split by subject, class and a stable hash of its name."""
    groups = defaultdict(list)
    for row in rows:
        _, category, _, label, _, _ = row
        if category in ("cat", "horse"):
            row[4] = "unseen"
        else:
            groups[category, label].append(row)
    for group in groups.values():
        group.sort(key=lambda row: hashlib.sha256(("fft-v1/" + row[0]).encode()).digest())
        for rank, row in enumerate(group):
            row[4] = "train" if rank < 120 else "validation" if rank < 160 else "test"


def main(cache):
    rows, feats, spectra, dimensions = [], [], {}, Counter()
    for j, (member, raw) in enumerate(images(cache)):
        gan, category, kind, _ = member.split("/")
        label = int(kind == "1_fake")
        source = gan if label else "photo"
        with Image.open(io.BytesIO(raw)) as original:
            dimensions[original.size] += 1
            if original.size != (N, N):
                raise ValueError((member, original.size))
            image = original.convert("RGB")
        base = render(image, 0)
        pixel_hash = hashlib.sha256(base.tobytes()).hexdigest()
        rows.append([member, category, source, label, "", pixel_hash])
        values = []
        for q in QUALITIES:
            vec, s = features(render(image, q) if q else base)
            values.append(vec)
            if q == 0 and category == "cat":
                spectra.setdefault(source, np.zeros_like(s, dtype=np.float64))
                spectra[source] += s
        feats.append(values)
        if (j + 1) % 400 == 0:
            print(j + 1, member, flush=True)
    arr = np.array(feats)
    print("Native dimensions", dimensions, "unique grayscale hashes", len({t[-1] for t in rows}))
    assign_splits(rows)
    print(Counter(r[4] for r in rows), flush=True)
    with (cache / "index.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    np.save(cache / "features.npy", arr, allow_pickle=False)
    np.savez(cache / "spectra.npz", **{k: v / 200 for k, v in spectra.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    main(parser.parse_args().cache)
