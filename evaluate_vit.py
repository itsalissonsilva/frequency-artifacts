"""Score locked models, keeping subject shifts separate from generator shifts."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from edges import folded, periodic_mask
from fetch import images
from paths import RESULTS
from train import score
from vit import SpectralViT, load, normalize

SEEDS = (17, 29, 43)
MODELS = [f"{kind}-{seed}" for kind in ["spectral", "ordered"] for seed in SEEDS]


def predict(folder, name, x):
    with np.load(folder / f"{name}.npz", allow_pickle=False) as data:
        mean, scale = data["mean"], data["scale"]
        if name == "linear":
            inputs = normalize(x, mean, scale).numpy().reshape(len(x), -1)
            return expit(inputs @ data["coef"] + data["intercept"])
        settings = json.loads((folder / f"{name}.json").read_text(encoding="utf8"))["settings"]
        model = SpectralViT(**settings)
        model.load_state_dict({k: torch.from_numpy(data[k]) for k in model.state_dict()})
    model.eval()
    with torch.inference_mode():
        return np.concatenate(
            [
                model(normalize(x[i : i + 128], mean, scale)).sigmoid().numpy()
                for i in range(0, len(x), 128)
            ]
        )


def periodic(cache, study, fresh):
    # First reproduce the saved scores for the original grayscale detector.
    _, y, rows = study
    keep = periodic_mask()
    x = np.load(cache / "edges.npy", allow_pickle=False, mmap_mode="r")[:, 0, keep]
    train = np.array([r["split"] == "train" for r in rows])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2500, tol=1e-7))
    model.fit(x[train], y[train])
    np.testing.assert_allclose(
        model.predict_proba(x)[:, 1], [float(r["periodic_png"]) for r in rows], atol=1e-9
    )
    features = []
    for i, (name, png) in enumerate(images(cache, "fresh.json")):
        assert name == fresh[2][i]["member"]
        with Image.open(io.BytesIO(png)) as im:
            features.append(folded(np.asarray(im.convert("RGB").convert("L")))[keep])
    return model.predict_proba(np.stack(features))[:, 1]


def groups(split, rows):
    cats = np.array([r["category"] for r in rows])
    if split != "study":
        return {
            split: np.ones(len(rows), bool),
            **{cat: cats == cat for cat in np.unique(cats).tolist()},
        }
    src = np.array([r["source"] for r in rows])
    masks = {"test": np.array([r["split"] == "test" for r in rows])}
    for cat in ["cat", "horse"]:
        for gan in ["progan", "stylegan", "stylegan2"]:
            if np.any((cats == cat) & (src == gan)):
                masks[cat + "/" + gan] = (cats == cat) & np.isin(src, ["photo", gan])
    return masks


def run(cache, quick):
    folder = cache / "checkpoints"
    datasets = {s: load(cache, s) for s in ["study", "confirmation", "fresh"]}
    hashes = [r["pixel_sha256"] for _, _, rows in datasets.values() for r in rows]
    assert len(set(hashes)) == len(hashes) == 6200
    print("Unique grayscale hashes:", len(hashes), flush=True)
    report, scores = {}, []
    for split in ["fresh", "confirmation", "study"]:
        x, y, rows = datasets[split]
        masks = groups(split, rows)
        keep = np.logical_or.reduce(list(masks.values()))
        values = x[keep]
        y = y[keep]
        models = ["linear", *MODELS]
        if not quick:
            models.append("mixed-17")
        predictions = {key: predict(folder, key, values) for key in models}
        for kind in ["spectral", "ordered"]:
            predictions[kind] = np.mean([predictions[f"{kind}-{s}"] for s in SEEDS], axis=0)
        if split != "fresh":
            predictions["periodic"] = np.array([float(r["periodic_png"]) for r in rows])[keep]
        elif not quick:
            predictions["periodic"] = periodic(cache, datasets["study"], datasets["fresh"])
        for name, mask in masks.items():
            which = mask[keep]
            report[name] = {k: score(y[which], p[which]) for k, p in predictions.items()}
            print(
                name,
                " ".join(f"{k}={m['accuracy']:.4f}" for k, m in report[name].items()),
                flush=True,
            )
        if quick:
            continue
        if split == "fresh":
            for q in [90, 70, 50]:
                jpg = np.load(cache / f"vit-fresh/jpeg{q}.npy", mmap_mode="r", allow_pickle=False)
                assert jpg.shape == x.shape and np.all(jpg[:, 0].max(axis=(1, 2)) > 0)
                metrics = {}
                for key in ["linear", "mixed-17", *[f"ordered-{s}" for s in SEEDS]]:
                    p = predict(folder, key, jpg)
                    predictions[f"{key}-q{q}"] = p
                    metrics[key] = score(y, p)
                p = np.mean([predictions[f"ordered-{s}-q{q}"] for s in SEEDS], axis=0)
                predictions[f"ordered-q{q}"] = p
                metrics["ordered"] = score(y, p)
                report[f"jpeg{q}"] = metrics
                print(q, metrics["ordered"], flush=True)
        if split == "study":
            # Track the same bus photograph across encodings.
            bus = next(
                i for i, r in enumerate(rows) if r["member"] == "progan/bus/0_real/17058.png"
            )
            assert rows[bus]["split"] == "test"
            variants = [x[bus]] + [
                np.load(cache / f"vit-study/jpeg{q}.npy", mmap_mode="r", allow_pickle=False)[bus]
                for q in (90, 70, 50)
            ]
            output = np.mean(
                [predict(folder, f"ordered-{s}", np.stack(variants)) for s in SEEDS], axis=0
            )
            bus_scores = dict(zip(["png", "jpeg90", "jpeg70", "jpeg50"], output.tolist()))
            print("Bus", bus_scores, flush=True)
        for j, idx in enumerate(np.flatnonzero(keep)):
            r = rows[idx]
            scores.append(
                dict(
                    member=r["member"],
                    split=r.get("split", split),
                    label=r["label"],
                    pixel_sha256=r["pixel_sha256"],
                    **{k: f"{p[j]:.12g}" for k, p in predictions.items()},
                )
            )
    if not quick:
        out = {
            "metrics": report,
            "bus": bus_scores,
            "training": {
                key: json.loads((folder / f"{key}.json").read_text(encoding="utf8"))
                for key in models
            },
        }
        (RESULTS / "vit-results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
        with (RESULTS / "vit-scores.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(scores[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--quick", action="store_true", help="Preview clean PNGs only")
    args = parser.parse_args()
    run(args.cache, args.quick)
