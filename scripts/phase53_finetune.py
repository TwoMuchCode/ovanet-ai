"""Offline EfficientNet last-convolution adaptation. Frozen Phase 4.6 folds."""
import json
import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.special import expit
from threadpoolctl import threadpool_limits

from scripts.phase46.features import backbone, prepare, tensor
from scripts.phase46.prepare import HOME, PACK, splits, verify
from scripts.phase46.train import FROZEN, calibrate, weights
from scripts.phase53_model import metrics


def adapt(net, maps, y, group, train, test, seed, device):
    from copy import deepcopy
    if set(group[train]) & set(group[test]):
        raise ValueError("Overlapping groups")
    torch.manual_seed(seed)
    # Frozen running statistics avoid updating batch normalization on tiny batches.
    stage = deepcopy(net.features[-1]).eval()
    stage[0].requires_grad_(True)
    head = nn.Linear(1280, 1).to(device)
    model = nn.Sequential(stage, nn.AdaptiveAvgPool2d(1), nn.Flatten(), head)
    opt = torch.optim.AdamW([dict(params=stage[0].parameters(), lr=.0001),
                             dict(params=head.parameters(), lr=.002)])
    mass = torch.tensor(weights(y[train], group[train]), device=device, dtype=torch.float32)
    labels = torch.tensor(y[train], device=device, dtype=torch.float32)
    # Fixed budget. Neither outer nor stress outcomes determine epoch count.
    for epoch in range(8):
        for ids in torch.randperm(len(train)).split(32):
            rows = train[ids.numpy()] + torch.randint(2, (len(ids),)).numpy()*len(y)
            logits = model(maps[rows]).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, labels[ids], weight=mass[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return model(maps[test]).flatten().cpu().numpy(), model


def run(out):
    d = verify(PACK)
    if (PACK/"manifest.sha256").read_text() != FROZEN:
        raise ValueError("Unexpected split")
    out.mkdir(exist_ok=False, parents=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    net = backbone("efficientnet_b0", HOME/"pretrained").to(device)
    images = [prepare(cv2.imread(str(PACK/(key+".jpg")), 0)) for key in d.key]
    with torch.no_grad():
        maps = torch.cat([net.features[:-1](tensor(images[i:i+12]).to(device))
                          for i in range(0, len(d), 12)])
        # Flips are used only for training indices. Never augment stress images.
        flipped = torch.zeros_like(maps)
        idx = np.flatnonzero(d.fold >= 0)
        for i in range(0, len(idx), 12):
            ids = idx[i:i+12]
            flipped[ids] = net.features[:-1](tensor([np.fliplr(images[k]) for k in ids]).to(device))
        maps = torch.cat([maps, flipped])
    y, g = d.y.to_numpy(), d.component.to_numpy()
    results = []
    with threadpool_limits(limits=2):
        for fold, tr, te in splits(d):
            inner = pd.read_csv(HOME/("stress-v1" if fold == 3 else "development-v2")/"inner.csv")
            part = inner[inner.fold == fold].set_index("key").loc[d.key.iloc[tr], "inner"].to_numpy()
            margins = np.full(len(y), np.nan)
            for j in range(3):
                a, b = tr[part != j], tr[part == j]
                margins[b], _ = adapt(net, maps, y, g, a, b, 5400+10*fold+j, device)
            cfg = calibrate(margins[tr], y[tr], g[tr])
            z, model = adapt(net, maps, y, g, tr, te, 5403+10*fold, device)
            p = expit(z*cfg["slope"]+cfg["offset"])
            results.append(d.iloc[te][["key", "component", "y"]].assign(
                fold=fold, score=p, decision=(p >= cfg["cut"]).astype(int)))
            torch.save(model.cpu().state_dict(), out/f"partial-{fold}.pt")
            (out/f"partial-{fold}.json").write_text(json.dumps(dict(**cfg, device=device, manifest=FROZEN)))
            print("Completed fold", fold, device, flush=True)
    data = pd.concat(results)
    data.to_csv(out/"predictions.csv", index=False)
    rows = [dict(split=name, unit="group" if grouped else "image", **metrics(subset, grouped))
            for name, subset in [("development", data[data.fold < 3]), ("stress", data[data.fold == 3])]
            for grouped in (False, True)]
    pd.DataFrame(rows).to_csv(out/"metrics.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    run(HOME.parent/"phase53"/"partial-v1")
