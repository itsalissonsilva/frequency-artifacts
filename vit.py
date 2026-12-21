"""Train a small patch transformer on frequency maps, using only the first six subjects."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F

from paths import RESULTS

torch.set_num_threads(2)


def load(cache, split):
    folder = cache / f"vit-{split}"
    x = np.load(folder / "maps.npy", mmap_mode="r", allow_pickle=False)
    with (folder / "index.csv").open(encoding="utf8") as f:
        info = list(csv.reader(f))
    assert len(x) == len(info)
    names = {"study": "predictions.csv", "confirmation": "confirmation.csv"}
    if split in names:
        with (RESULTS / names[split]).open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        assert [(r["member"], r["pixel_sha256"]) for r in rows] == [tuple(i) for i in info]
    else:
        rows = [
            {
                "member": name,
                "pixel_sha256": digest,
                "category": name.split("/")[1],
                "label": int("/1_fake/" in name),
            }
            for name, digest in info
        ]
    return x, np.array([int(r["label"]) for r in rows]), rows


class SpectralViT(nn.Module):
    def __init__(self, channels, width=48, patch=4, depth=2, drop=0.1, readout="mean"):
        super().__init__()
        self.tokens = nn.Conv2d(channels, width, kernel_size=patch, stride=patch)
        self.pos = nn.Parameter(torch.empty(1, (16 // patch) ** 2, width))
        nn.init.trunc_normal_(self.pos, std=0.05)
        self.blocks = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    width,
                    4,
                    width * 2,
                    dropout=drop,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(depth)
            ]
        )
        self.readout = readout
        if readout == "mean":
            self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        elif readout == "ordered":
            self.head = nn.Sequential(
                nn.LayerNorm(width), nn.Flatten(), nn.Linear(width * (16 // patch) ** 2, 1)
            )
        else:
            raise ValueError(readout)

    def forward(self, x):
        t = self.tokens(x).flatten(2).transpose(1, 2)
        encoded = self.blocks(t + self.pos)
        return self.head(encoded.mean(1) if self.readout == "mean" else encoded).squeeze(-1)


def normalize(x, mean, scale):
    return torch.from_numpy(np.clip((x - mean) / scale, -6, 6).astype(np.float32))


def evaluate(model, x, y):
    model.eval()
    with torch.inference_mode():
        a = torch.cat([model(batch) for batch in x.split(128)])
    return {
        "loss": F.binary_cross_entropy_with_logits(a, y).item(),
        "accuracy": np.mean((a.numpy() >= 0) == y.numpy()).item(),
        "auc": float(roc_auc_score(y.numpy(), a.numpy())),
    }


def build(cache, train_x, train_y, val_x, val_y, settings, name, seed, epochs=18):
    torch.manual_seed(seed)
    folder = cache / "checkpoints"
    folder.mkdir(exist_ok=True)
    mean = train_x.mean(0)
    scale = train_x.std(0).clip(0.001)
    x = normalize(train_x, mean, scale)
    vx = normalize(val_x, mean, scale)
    y, vy = [torch.tensor(v, dtype=torch.float32) for v in (train_y, val_y)]
    model = SpectralViT(**settings)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00008)
    history = []
    best = float("inf")
    t = time.time()
    print(name, seed, "parameters", sum(p.numel() for p in model.parameters()), flush=True)
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(y)).split(64):
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(x[idx]), y[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        schedule.step()
        row = evaluate(model, vx, vy)
        row["epoch"] = epoch + 1
        history.append(row)
        if row["loss"] < best:
            best = row["loss"]
            chosen = row
            np.savez(
                folder / f"{name}-{seed}.npz",
                mean=mean,
                scale=scale,
                **{k: v.detach().numpy() for k, v in model.state_dict().items()},
            )
        if epoch in [0, 3, 7, 11, epochs - 1]:
            print(
                f"{epoch + 1:02d}  val loss {row['loss']:.4f}  acc {row['accuracy']:.4f}  "
                f"auc {row['auc']:.4f}   {time.time() - t:.1f}s",
                flush=True,
            )
    report = {"seed": seed, "settings": settings, "history": history, "best": chosen}
    (folder / f"{name}-{seed}.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print("Selected", chosen, flush=True)


def fit(cache, seeds, ordered):
    raw, y, rows = load(cache, "study")
    tr, va = [np.array([r["split"] == key for r in rows]) for key in ["train", "validation"]]
    assert (tr.sum(), va.sum()) == (1440, 480)
    for seed in seeds:
        if ordered:
            build(
                cache,
                raw[tr],
                y[tr],
                raw[va],
                y[va],
                {"channels": 33, "readout": "ordered"},
                "ordered",
                seed,
                epochs=12,
            )
        else:
            build(cache, raw[tr], y[tr], raw[va], y[va], {"channels": 33}, "spectral", seed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    cli.add_argument("--ordered", action="store_true")
    arg = cli.parse_args()
    fit(arg.cache, arg.seeds, arg.ordered)
