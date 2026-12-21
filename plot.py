"""Redraw the saved projections and error rates, optionally including mean spectra."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from paths import FIGURES, RESULTS

SOURCES = ("photo", "progan", "stylegan", "stylegan2")
NAMES = ("Photographs", "ProGAN", "StyleGAN", "StyleGAN2")
INK = ["#1c6399", "#ca4b12", "#12855d", "#8050af"]
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
        "axes.titlepad": 11,
        "axes.labelpad": 6,
        "axes.edgecolor": "#49545f",
        "axes.linewidth": 0.9,
        "text.color": "#182335",
        "axes.labelcolor": "#182335",
    }
)


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(
        FIGURES / ("frequency-" + name + ".png"), dpi=175, bbox_inches="tight", pad_inches=0.11
    )
    plt.close(fig)


def spectra(cache):
    with np.load(cache / "spectra.npz", allow_pickle=False) as archive:
        data = {name: archive[name] for name in SOURCES}
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.55))
    fig.subplots_adjust(left=0.06, right=0.995, bottom=0.12, top=0.905, wspace=0.075, hspace=0.095)
    for i, (s, n) in enumerate(zip(SOURCES, NAMES)):
        m = data[s]
        axes[0, i].set_title(n)
        axes[0, i].imshow(m, cmap="gray", vmin=5.0, vmax=10.5, interpolation="nearest")
        if i:
            diff = axes[1, i].imshow(
                m - data["photo"], vmin=-0.65, vmax=0.65, cmap="RdBu_r", interpolation="nearest"
            )
        for ax in axes[:, i]:
            ax.set_axis_off()
    fig.text(0.031, 0.713, "Mean log magnitude", rotation=90, ha="center", va="center")
    fig.text(0.031, 0.311, "Minus photo mean", rotation=90, ha="center", va="center")
    cb = fig.colorbar(
        diff,
        cax=fig.add_axes([0.099, 0.30, 0.157, 0.028]),
        orientation="horizontal",
        ticks=[-0.65, 0, 0.65],
    )
    cb.ax.tick_params(labelsize=9, length=3)
    cb.outline.set_visible(False)
    fig.text(0.178, 0.361, "Difference in log amplitude", ha="center", fontsize=9)
    fig.text(0.178, 0.202, "Blue is lower\nRed is higher", ha="center", va="top", fontsize=10)
    save(fig, "spectra")


def maps():
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.35))
    fig.subplots_adjust(wspace=0.14, bottom=0.12, top=0.8, left=0.045, right=0.99)
    for ax, method, title in zip(
        axes, ["differences", "periodic"], ["Changes between rings", "Periodic contrast"]
    ):
        with (RESULTS / f"umap-{method}.csv").open(encoding="utf8") as f:
            points = list(csv.DictReader(f))
        xy = np.array([[p["u1"], p["u2"]] for p in points], float)
        sources = np.array([p["source"] for p in points])
        colors = np.array([INK[SOURCES.index(s)] for s in sources])
        order = np.random.default_rng(17).permutation(len(points))
        ax.scatter(
            *xy[order].T, c=colors[order], s=16, alpha=0.81, linewidths=0.18, edgecolors="white"
        )
        ax.set_title(title, fontsize=13)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.margins(0.055)
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
    handles = [
        Line2D([], [], color=c, marker="o", ms=7, ls="none", label=n) for c, n in zip(INK, NAMES)
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, handletextpad=0.15)
    save(fig, "umap")


def jpeg():
    stats = json.loads((RESULTS / "results.json").read_text(encoding="utf8"))["models"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.35))
    fig.subplots_adjust(bottom=0.14, top=0.76, left=0.081, right=0.98, wspace=0.25)
    for model, caption, color, marker in [
        ("periodic", "Trained on PNG", INK[0], "o"),
        ("augmented", "Trained on PNG, JPEG 90 and JPEG 70", INK[1], "s"),
    ]:
        rows = [stats[model]["results"]["test"][str(q)] for q in (0, 90, 70, 50)]
        for ax, key, title in zip(
            axes, ["recall", "fpr"], ["ProGAN images detected", "Photographs flagged by mistake"]
        ):
            ax.plot(
                range(4),
                [row[key] for row in rows],
                color=color,
                marker=marker,
                ms=6,
                lw=2,
                label=caption,
            )
            ax.set_title(title, fontsize=12)
            ax.set_xticks(range(4), ["PNG", "JPEG 90", "JPEG 70", "JPEG 50"], fontsize=10)
            ax.set_ylim(-0.035, 1.035)
            ax.set_yticks(np.arange(0, 1.01, 0.2))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y", alpha=0.24)
            ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    save(fig, "jpeg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cache", type=Path, nargs="?", help="Directory with spectra.npz from extract.py"
    )
    cache = parser.parse_args().cache
    if cache is not None:
        spectra(cache)
    maps()
    jpeg()
