"""Recompute the original PNG results from the saved probabilities without ML packages."""

import csv
import json
from bisect import bisect_left, bisect_right
from math import isclose

from paths import RESULTS


def read_scores(filename):
    with (RESULTS / filename).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def report(filename):
    return json.loads((RESULTS / filename).read_text(encoding="utf-8"))


def select(rows, group):
    """A photo is shared across comparisons of generators for the same subject."""
    if group == "all":
        return rows
    if group in {"validation", "test", "fresh", "confirmation"}:
        return [row for row in rows if row["split"] == group]

    subject, _, generator = group.partition("/")
    selected = []
    for row in rows:
        source, category, _, _ = row["member"].split("/")
        if category == subject and (not generator or row["label"] == "0" or source == generator):
            selected.append(row)
    return selected


def metrics(rows, column):
    photos, generated = [], []
    for row in rows:
        label, score = row["label"], float(row[column])
        if label not in ("0", "1") or not 0 <= score <= 1:
            raise ValueError(f"Invalid label or score for {row['member']} in {column}")
        (generated if label == "1" else photos).append(score)

    if not photos or not generated:
        raise ValueError(f"Both classes are required for {column}")
    fp = sum(p >= 0.5 for p in photos)
    tp = sum(p >= 0.5 for p in generated)
    tn = len(photos) - fp
    fn = len(generated) - tp
    # Each generated image earns one point per lower photo score and half a point per tie.
    photos.sort()
    twice_wins = sum(bisect_left(photos, p) + bisect_right(photos, p) for p in generated)
    return {
        "n": len(rows),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": (tn + tp) / len(rows),
        "recall": tp / len(generated),
        "fpr": fp / len(photos),
        "auc": twice_wins / (2 * len(photos) * len(generated)),
    }


def check(rows, group, column, expected, *, show=False):
    actual = metrics(select(rows, group), column)
    for name, value in actual.items():
        if not isclose(value, expected[name], abs_tol=1e-12, rel_tol=0):
            raise ValueError(f"{group} {column} {name}: got {value}, expected {expected[name]}")
    if show:
        correct = actual["tn"] + actual["tp"]
        sample = "confirmation" if group == "all" else group
        print(
            f"{sample:16} {column:18} {correct:4}/{actual['n']:<4} "
            f"{actual['accuracy']:8.2%} {actual['fp']:4} {actual['fn']:4}"
        )


def main():
    print(f"{'Sample':16} {'Score':18} {'Correct':9} {'Accuracy':>8}   FP   FN")
    study = read_scores("predictions.csv")
    for model, details in report("results.json")["models"].items():
        column = f"{model}_png"
        check(study, "validation", column, details["validation"])
        for group, encodings in details["results"].items():
            check(study, group, column, encodings["0"], show=group == "test")

    confirmation = read_scores("confirmation.csv")
    for model, groups in report("confirmation.json").items():
        for group, encodings in groups.items():
            check(confirmation, group, f"{model}_png", encodings["0"], show=group == "all")

    scores = read_scores("vit-scores.csv")
    for group, models in report("vit-results.json")["metrics"].items():
        if group.startswith("jpeg"):
            continue
        for model, expected in models.items():
            show = (
                group == "fresh" and model in {"linear", "spectral", "ordered", "periodic"}
            ) or ("/" in group and model == "ordered")
            check(scores, group, model, expected, show=show)
    print("Original PNG counts, accuracy, recall, false positive rates and ROC AUC agree.")


if __name__ == "__main__":
    main()
