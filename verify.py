"""Recompute PNG and JPEG results from the saved probabilities without ML packages."""

import csv
import json
from bisect import bisect_left, bisect_right
from math import isclose

from paths import RESULTS

QUALITIES = (90, 70, 50)
SEEDS = (17, 29, 43)
COMPRESSION_MODELS = {"ordered", "ordered-17", "mixed-17"}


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
            f"{actual['accuracy']:8.3%} {actual['fp']:4} {actual['fn']:4}"
        )


def check_baseline(rows, group, model, encodings, show):
    for quality in (0, *QUALITIES):
        column = f"{model}_{quality or 'png'}"
        check(rows, group, column, encodings[str(quality)], show=show and quality == 0)


def check_mean(row, model, suffix=""):
    """Compare the stored probability with the mean before applying the cutoff."""
    scores = [float(row[f"{model}-{seed}{suffix}"]) for seed in SEEDS]
    recorded = float(row[model + suffix])
    mean = sum(scores) / len(scores)
    # The experiment averaged in float32. The CSV holds twelve significant digits.
    if not isclose(mean, recorded, rel_tol=2e-7) or (mean >= 0.5) != (recorded >= 0.5):
        raise ValueError(f"Seed mean differs for {row['member']} in {model}{suffix}")


def check_jpeg(scores, reports):
    fresh = select(scores, "fresh")
    if len(fresh) != 1600:
        raise ValueError("Expected JPEG scores for the four new subjects")
    expected = {"linear", "mixed-17", "ordered", *(f"ordered-{s}" for s in SEEDS)}
    changes = []
    for quality in QUALITIES:
        suffix = f"-q{quality}"
        group = f"jpeg{quality}"
        models = reports[group]
        if set(models) != expected:
            raise ValueError(f"Unexpected model list for {group}")
        for row in scores:
            if row["split"] == "fresh":
                check_mean(row, "ordered", suffix)
            elif any(row[name + suffix] for name in models):
                raise ValueError(f"Unexpected JPEG score for {row['member']} in {group}")
        for model, reference in models.items():
            check(fresh, "fresh", model + suffix, reference, show=model in COMPRESSION_MODELS)

        # Count changes on matched images, which cannot be inferred from accuracy alone.
        lost = gained = 0
        for row in fresh:
            label = int(row["label"])
            png_correct = (float(row["ordered"]) >= 0.5) == label
            jpeg_correct = (float(row["ordered" + suffix]) >= 0.5) == label
            lost += png_correct and not jpeg_correct
            gained += jpeg_correct and not png_correct
        changes.append((quality, lost, gained))
    return changes


def main():
    print(f"{'Sample':16} {'Score':18} {'Correct':9} {'Accuracy':>8}   FP   FN")
    study = read_scores("predictions.csv")
    for model, details in report("results.json")["models"].items():
        check(study, "validation", f"{model}_png", details["validation"])
        for group, encodings in details["results"].items():
            check_baseline(study, group, model, encodings, show=group == "test")

    confirmation = read_scores("confirmation.csv")
    for model, groups in report("confirmation.json").items():
        for group, encodings in groups.items():
            check_baseline(confirmation, group, model, encodings, show=group == "all")

    scores = read_scores("vit-scores.csv")
    reports = report("vit-results.json")["metrics"]
    for row in scores:
        check_mean(row, "ordered")
        check_mean(row, "spectral")
    for group, models in reports.items():
        if group.startswith("jpeg"):
            continue
        for model, expected in models.items():
            show = (
                group == "fresh"
                and model in COMPRESSION_MODELS | {"linear", "spectral", "periodic"}
            ) or ("/" in group and model == "ordered")
            check(scores, group, model, expected, show=show)

    changes = check_jpeg(scores, reports)
    print("\nOrdered ViT decisions on the same 1,600 images")
    print("JPEG quality     Correct to wrong     Wrong to correct")
    for quality, lost, gained in changes:
        print(f"{quality:12} {lost:20} {gained:20}")
    print("PNG and JPEG counts, accuracy, recall, false positive rates and ROC AUC agree.")


if __name__ == "__main__":
    main()
