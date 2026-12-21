"""Diagnostic ablations after scoring. Keep the chosen linear penalty fixed."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from paths import RESULTS
from train import score
from vit import load, normalize


def controls(cache):
    x, y, rows = load(cache, "study")
    train = np.array([r["split"] == "train" for r in rows])
    fresh, labels, _ = load(cache, "fresh")
    folder = cache / "checkpoints"
    history = json.loads((folder / "linear.json").read_text(encoding="utf8"))
    c = min(history, key=lambda run: run["loss"])["C"]
    with np.load(folder / "linear.npz", allow_pickle=False) as z:
        a = normalize(x[train], z["mean"], z["scale"]).numpy()
        b = normalize(fresh, z["mean"], z["scale"]).numpy()
    channels = {
        "luma-magnitude": [0, 3, 6],
        "all-magnitude": list(range(9)),
        "all-fourier": list(range(27)),
        "luma-dct": [27, 30],
        "chroma-dct": [28, 29, 31, 32],
        "all-dct": list(range(27, 33)),
    }
    results = {}
    for name, idx in channels.items():
        model = LogisticRegression(C=c, max_iter=1000, tol=1e-6)
        model.fit(a[:, idx].reshape(len(a), -1).astype("float64"), y[train])
        scores = model.predict_proba(b[:, idx].reshape(len(b), -1))[:, 1]
        results[name] = dict(channels=idx, C=c, **score(labels, scores))
        print(name, results[name]["accuracy"], flush=True)
    (RESULTS / "controls.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    controls(parser.parse_args().cache)
