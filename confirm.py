"""Score untouched subjects after locking the periodic models and threshold."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from edges import folded, periodic_mask
from extract import QUALITIES, render
from fetch import images
from paths import RESULTS
from train import designs, read, score


def confirm(cache):
    x, meta = read(cache)
    X = designs(x, cache)["periodic"]
    train = meta["split"] == "train"
    known = set(meta["pixel_sha256"])
    models = {}
    with (RESULTS / "predictions.csv").open(encoding="utf8") as f:
        previous = list(csv.DictReader(f))
    # Freeze both policies before opening either new category.
    for label, k, c in [("periodic", 1, 0.1), ("augmented", 3, 10.0)]:
        fit = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2500, tol=1e-7))
        fit.fit(X[train, :k].reshape(-1, X.shape[-1]), np.repeat(meta["label"][train], k))
        np.testing.assert_allclose(
            fit.predict_proba(X[:, 0])[:, 1],
            [float(p[label + "_png"]) for p in previous],
            atol=1e-9,
        )
        models[label] = fit
    info, values = [], []
    for name, png in images(cache, "confirm.json"):
        with Image.open(io.BytesIO(png)) as im:
            assert im.size == (256, 256)
            rgb = im.convert("RGB")
        digest = hashlib.sha256(render(rgb, 0).tobytes()).hexdigest()
        if digest in known:
            raise ValueError("Duplicate grayscale data")
        known.add(digest)
        _, cat, kind, _ = name.split("/")
        info.append([name, cat, int(kind == "1_fake"), digest])
        values.append([folded(render(rgb, q)) for q in QUALITIES])
    new = np.array(values)[:, :, periodic_mask()]
    assert new.shape == (800, 4, 45)
    cats = np.array([r[1] for r in info])
    y = np.array([r[2] for r in info])
    scores, report = {}, {}
    for name, model in models.items():
        scores[name] = np.stack([model.predict_proba(new[:, i])[:, 1] for i in range(4)], axis=1)
        report[name] = {}
        for cat in ["bicycle", "chair", "all"]:
            mask = (cats == cat) if cat != "all" else np.ones(len(cats), bool)
            report[name][cat] = {
                str(q): score(y[mask], scores[name][mask, i]) for i, q in enumerate(QUALITIES)
            }
            print(name, cat, report[name][cat]["0"])
    with (RESULTS / "confirmation.csv").open("w", encoding="utf8", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(
            ["member", "category", "label", "pixel_sha256"]
            + [f"{n}_{q or 'png'}" for n in models for q in QUALITIES]
        )
        for j, row in enumerate(info):
            wr.writerow(row + [f"{v:.12g}" for a in scores.values() for v in a[j]])
    (RESULTS / "confirmation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    confirm(parser.parse_args().cache)
