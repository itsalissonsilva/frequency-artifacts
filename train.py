"""Fit five feature sets and a JPEG-augmented variant using the training rows."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from edges import FREQUENCIES, periodic_mask
from extract import QUALITIES
from paths import RESULTS

PENALTIES = (0.01, 0.1, 1.0, 10.0)
SOURCES = ("photo", "progan", "stylegan", "stylegan2")


def read(cache):
    with (cache / "index.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    X = np.load(cache / "features.npy", allow_pickle=False)
    assert X.shape == (len(rows), len(QUALITIES), 383) and np.isfinite(X).all()
    meta = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    meta["label"] = meta["label"].astype(int)
    if len(set(meta["pixel_sha256"])) != len(rows):
        raise ValueError("Check for duplicate images before fitting")
    return X, meta


def designs(x, cache):
    p = x[:, :, :127]
    d = np.diff(p, axis=2)
    edges = np.load(cache / "edges.npy", allow_pickle=False)
    assert edges.shape == (len(x), len(QUALITIES), 3 * len(FREQUENCIES))
    periodic = edges[:, :, periodic_mask()]
    return {
        "contrast": p[:, :, 95:127].mean(2, keepdims=True) - p[:, :, 31:63].mean(2, keepdims=True),
        "profile": p,
        "differences": d,
        "spatial": np.concatenate((d, x[:, :, 127:]), axis=2),
        "periodic": periodic,
        "augmented": periodic,
    }


def score(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred >= 0.5, labels=[0, 1]).ravel().tolist()
    return {
        "n": len(y),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "auc": float(roc_auc_score(y, pred)),
        "accuracy": (tp + tn) / len(y),
        "recall": tp / (tp + fn),
        "fpr": fp / (fp + tn),
    }


def compare(cache):
    RESULTS.mkdir(exist_ok=True)
    x, meta = read(cache)
    y, src, cat = meta["label"], meta["source"], meta["category"]
    train, val, test = [meta["split"] == k for k in ("train", "validation", "test")]
    assert not np.isin(cat[train | val], ["cat", "horse"]).any()
    assert np.isin(src[train | val], ["photo", "progan"]).all()
    groups = {"test": test}
    for c in ["cat", "horse"]:
        for s in SOURCES[1:]:
            if ((cat == c) & (src == s)).any():
                groups[f"{c}/{s}"] = (cat == c) & np.isin(src, ["photo", s])
    results, raw = {}, {}
    for name, X in designs(x, cache).items():
        # Variant 0 is the decoded PNG. Only training data receive augmentation.
        k = 3 if name == "augmented" else 1
        xfit = X[train, :k].reshape(-1, X.shape[-1])
        yfit = np.repeat(y[train], k)
        fit, losses = [], []
        for c in PENALTIES:
            model = make_pipeline(
                StandardScaler(), LogisticRegression(C=c, max_iter=2500, tol=1e-7)
            )
            model.fit(xfit, yfit)
            losses.append(float(log_loss(y[val], model.predict_proba(X[val, 0]))))
            fit.append(model)
        best = int(np.argmin(losses))
        chosen = fit[best]
        probs = np.stack(
            [chosen.predict_proba(X[:, i])[:, 1] for i in range(len(QUALITIES))], axis=1
        )
        raw[name] = probs
        report = {
            "inputs": X.shape[-1],
            "train": len(xfit),
            "C": PENALTIES[best],
            "validation_log_loss": losses,
            "validation": score(y[val], probs[val, 0]),
            "results": {},
        }
        for group, mask in groups.items():
            report["results"][group] = {
                str(q): score(y[mask], probs[mask, i]) for i, q in enumerate(QUALITIES)
            }
        results[name] = report
        print(name, report["C"], report["results"]["test"]["0"], flush=True)
    # Include all image scores so the reported counts can be recomputed.
    with (RESULTS / "predictions.csv").open("w", newline="", encoding="utf8") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow([*meta] + [f"{n}_{q or 'png'}" for n in raw for q in QUALITIES])
        for j in range(len(y)):
            wr.writerow(
                [a[j] for a in meta.values()]
                + [f"{p:.12g}" for scores in raw.values() for p in scores[j]]
            )
    out = {
        "penalties": PENALTIES,
        "conditions": ["png", "jpeg90", "jpeg70", "jpeg50"],
        "split": {k: int(np.sum(meta["split"] == k)) for k in np.unique(meta["split"])},
        "models": results,
    }
    (RESULTS / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    compare(parser.parse_args().cache)
