"""Compare DCT maps of the same 1,600 held-out examples before and after compression."""

import argparse
import csv
from pathlib import Path

import numpy as np

from plot import plt, save


def compare(cache):
    root = cache / "vit-fresh"
    with (root / "index.csv").open(encoding="utf8") as f:
        synthetic = np.array(["/1_fake/" in name for name, _ in csv.reader(f)])
    assert synthetic.sum() == (~synthetic).sum() == 800
    maps = []
    for name in ("maps", "jpeg70"):
        dct = np.load(root / f"{name}.npy", mmap_mode="r", allow_pickle=False)[:, 27:30]
        maps.append(dct[synthetic].mean(0) - dct[~synthetic].mean(0))
    limit = np.ceil(np.max(np.abs(maps)) * 10) / 10
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.7))
    fig.subplots_adjust(left=0.10, right=0.88, top=0.91, bottom=0.12, wspace=0.09, hspace=0.13)
    for i, row in enumerate(axes):
        for j, ax in enumerate(row):
            image = ax.imshow(
                maps[i][j], cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="none"
            )
            ticks = [0, 4, 8, 12, 15]
            ax.set_xticks(ticks if i else [])
            ax.set_yticks(ticks if j == 0 else [])
            ax.tick_params(labelsize=9, length=2)
            if j == 0:
                ax.set_ylabel(["Original PNG", "JPEG 70"][i], labelpad=10)
            if i == 0:
                ax.set_title(["Luminance", "Red − green", "Blue − green"][j])
            print(i, j, float(maps[i][j].min()), float(maps[i][j].max()), flush=True)
    cb = fig.colorbar(
        image, cax=fig.add_axes([0.90, 0.23, 0.019, 0.58]), ticks=np.linspace(-limit, limit, 5)
    )
    cb.ax.tick_params(labelsize=9)
    cb.outline.set_visible(False)
    fig.text(0.49, 0.024, "DCT coefficient index", ha="center")
    fig.text(0.91, 0.87, "ProGAN", ha="center", fontsize=10)
    fig.text(0.91, 0.84, "higher", ha="center", fontsize=10)
    fig.text(0.91, 0.18, "Photos", ha="center", fontsize=10)
    fig.text(0.91, 0.15, "higher", ha="center", fontsize=10)
    save(fig, "dct")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    compare(parser.parse_args().cache)
