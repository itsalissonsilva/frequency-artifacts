"""Fit an unsupervised UMAP on the four equal-sized cat groups, for display only."""

import argparse
import csv
from pathlib import Path

import umap
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from paths import RESULTS
from train import SOURCES, designs, read


def map_cats(cache, design):
    x, meta = read(cache)
    d = designs(x, cache)[design][:, 0]
    scale = StandardScaler().fit(d[meta["split"] == "train"])
    mask = meta["category"] == "cat"
    X = scale.transform(d[mask])
    assert X.shape[0] == 800
    reducer = umap.UMAP(
        n_neighbors=25, min_dist=0.12, n_components=2, metric="euclidean", random_state=42, n_jobs=1
    )
    xy = reducer.fit_transform(X)
    # Count neighbours before projection.
    neighbours = (
        NearestNeighbors(n_neighbors=15, metric="euclidean")
        .fit(X)
        .kneighbors(return_distance=False)
    )
    labels = meta["source"][mask]
    agreement = (labels[neighbours] == labels[:, None]).sum(axis=1)
    summary = {name: float(agreement[labels == name].mean() / 15) for name in SOURCES}
    print("Top-15 neighbour agreement", summary)
    with (RESULTS / f"umap-{design}.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["member", "source", "u1", "u2", "same_source_15"])
        for name, src, (a, b), k in zip(meta["member"][mask], labels, xy, agreement, strict=True):
            w.writerow([name, src, a, b, k])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    for design in ["differences", "periodic"]:
        map_cats(args.cache, design)
