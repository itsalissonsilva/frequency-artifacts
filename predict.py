"""Score native 256 × 256 images with the three ordered ViT checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate_vit import SEEDS, predict
from spectral import spectral_image


def classify(folder, paths):
    features = []
    for path in paths:
        with Image.open(path) as image:
            if image.size != (256, 256):
                raise ValueError(f"{path} is {image.size}. Expected a native 256 × 256 image.")
            features.append(spectral_image(np.asarray(image.convert("RGB"))))
    batch = np.stack(features)
    scores = np.stack([predict(folder, f"ordered-{seed}", batch) for seed in SEEDS])
    return [
        {
            "file": str(path),
            "mean_score": float(avg),
            "above_cutoff": bool(avg >= 0.5),
            "seed_scores": {str(seed): float(value) for seed, value in zip(SEEDS, values)},
        }
        for path, avg, values in zip(paths, scores.mean(0), scores.T)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(classify(args.checkpoints, args.images), indent=2))
