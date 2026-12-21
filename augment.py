"""Train the ordered ViT with JPEG copies of the same training rows."""

import argparse
from pathlib import Path

import numpy as np

from vit import build, load


def augment(cache):
    raw, y, rows = load(cache, "study")
    assert all(r["split"] in ["train", "validation", "test"] for r in rows[:2400])
    masks = [np.array([r["split"] == k for r in rows[:2400]]) for k in ("train", "validation")]
    variants = [raw[:2400]] + [
        np.load(cache / f"vit-study/jpeg{q}.npy", mmap_mode="r", allow_pickle=False)
        for q in (90, 70)
    ]
    tr, va = masks

    def combine(mask):
        return np.concatenate([v[mask] for v in variants]), np.tile(y[:2400][mask], 3)

    build(
        cache,
        *combine(tr),
        *combine(va),
        {"channels": 33, "readout": "ordered"},
        "mixed",
        17,
        epochs=12,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    augment(parser.parse_args().cache)
