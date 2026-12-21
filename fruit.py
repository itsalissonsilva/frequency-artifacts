"""Plot generated and photographed apples with identical grayscale FFT settings."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import numpy as np
from PIL import Image

from fetch import FILE, SIZE, Window, retrieve
from paths import FIGURES

matplotlib.use("Agg")
import hashlib

import matplotlib.pyplot as plt


def picture(path, out):
    with Image.open(path) as src:
        if src.size != (256, 256):
            raise ValueError("Expected a native 256 × 256 apple image")
        a = np.array(src.convert("RGB"))
        y = np.asarray(src.convert("L"))
    print(path.name, hashlib.sha256(path.read_bytes()).hexdigest(), a.shape, flush=True)
    spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(y))))
    fig = plt.figure(figsize=(11, 5.5))
    left = fig.add_axes([0.022, 0.149, 0.403, 0.806])
    left.imshow(a, interpolation="nearest")
    left.set_axis_off()
    right = fig.add_axes([0.558, 0.149, 0.403, 0.806])
    delta = 0.5 / y.shape[0]
    right.imshow(
        spec,
        cmap="gray",
        origin="lower",
        extent=(-0.5 - delta, 0.5 - delta, -0.5 - delta, 0.5 - delta),
        vmin=2.5,
        vmax=13,
        interpolation="nearest",
    )
    right.set(xlim=(-0.5, 0.5), ylim=(-0.5, 0.5))
    for axis in [right.xaxis, right.yaxis]:
        axis.set_ticks([-0.5, -0.25, 0, 0.25, 0.5], labels=["−0.5", "−0.25", "0", "0.25", "0.5"])
    for side in ["top", "right"]:
        right.spines[side].set_visible(False)
    for side in ["bottom", "left"]:
        right.spines[side].set_linewidth(1.25)
        right.spines[side].set_position(("outward", 5))
    right.tick_params(direction="out", length=4, width=1, pad=4, labelsize=14)
    right.set_xlabel(r"$k_x$", size=22, labelpad=0)
    right.set_ylabel(r"$k_y$", size=22, labelpad=4, rotation=0, ha="right", va="center")
    fig.savefig(out, dpi=168)
    plt.close(fig)


MEMBER = "cyclegan/apple/1_fake/n07749192_11610_fake.png"
DIGEST = "4c6357f66df75af843987698c9acbf25277a2c9e1e49e997269adeaf4faad4b3"
PHOTO_MEMBER = "cyclegan/apple/0_real/n07740461_13931_real.png"
PHOTO_DIGEST = "797a23a1ffb65745dd566e672feb0eda440a9919e2281706df842ce293fc3716"


def sample(cache, filename, member, digest):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / filename
    if not path.exists():
        directory = retrieve(cache / (FILE + ".end"), SIZE - 23500000, SIZE)
        with ZipFile(Window(directory, SIZE - len(directory))) as z:
            record = z.getinfo(member)
            lo = record.header_offset
            hi = min(i.header_offset for i in z.infolist() if i.header_offset > lo)
            z.fp = Window(retrieve(cache / (path.stem + ".bin"), lo, hi), lo)
            path.write_bytes(z.read(record))
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected image for {member}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    folder = parser.parse_args().cache
    FIGURES.mkdir(exist_ok=True)
    picture(sample(folder, "apple16.png", MEMBER, DIGEST), FIGURES / "frequency-fruit.png")
    picture(
        sample(folder, "apple-photo.png", PHOTO_MEMBER, PHOTO_DIGEST),
        FIGURES / "frequency-apple-photo.png",
    )
