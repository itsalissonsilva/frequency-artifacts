"""A matched linear comparison on the ViT inputs, selecting C on validation only."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from paths import RESULTS


def linear(cache):
    raw = np.load(cache / "vit-study/maps.npy", mmap_mode="r", allow_pickle=False)
    with (RESULTS / "predictions.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    y = np.array([int(r["label"]) for r in rows])
    tr, va = [np.array([r["split"] == k for r in rows]) for k in ["train", "validation"]]
    out = cache / "checkpoints"
    out.mkdir(exist_ok=True)
    mean = raw[tr].mean(0)
    scale = raw[tr].std(0).clip(0.001)
    train = np.clip((raw[tr] - mean) / scale, -6, 6).reshape(tr.sum(), -1).astype("float64")
    valid = np.clip((raw[va] - mean) / scale, -6, 6).reshape(va.sum(), -1).astype("float64")
    hist = []
    best = float("inf")
    for c in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        model = LogisticRegression(C=c, max_iter=1000, tol=1e-6).fit(train, y[tr])
        prob = model.predict_proba(valid)[:, 1]
        loss = float(log_loss(y[va], prob))
        row = {
            "C": c,
            "loss": loss,
            "accuracy": float(((prob >= 0.5) == y[va]).mean()),
            "auc": float(roc_auc_score(y[va], prob)),
        }
        print(row, flush=True)
        hist.append(row)
        if loss < best:
            best = loss
            np.savez(
                out / "linear.npz",
                coef=model.coef_[0],
                intercept=model.intercept_[0],
                mean=mean,
                scale=scale,
            )
    (out / "linear.json").write_text(json.dumps(hist, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    linear(parser.parse_args().cache)
