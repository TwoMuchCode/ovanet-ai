"""Offline research only. No imports from the deployed application."""
from io import BytesIO
import hashlib
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from PIL import Image
import torch
from torch import nn
from torchvision import models, transforms


def tensor(content):
    with Image.open(BytesIO(content)) as image:
        return transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225])
        ])(image.convert("L").convert("RGB"))


def build(pretrained=True):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.resnet18(weights=weights)
    net.requires_grad_(False)
    net.fc = nn.Linear(net.fc.in_features, 1)
    return net.eval()


def load_cpu(path):
    net = build(False)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()


def gradcam(net, content):
    """Return experimental sigmoid output and normalized positive-class heatmap."""
    x = tensor(content)[None].to(next(net.parameters()).device).requires_grad_()
    saved = []
    hook = net.layer4.register_forward_hook(lambda _m, _x, out: saved.append(out))
    try:
        score = net(x).squeeze()
        grad = torch.autograd.grad(score, saved[0])[0]
        cam = (saved[0] * grad.mean((2, 3), keepdim=True)).sum(1, keepdim=True).relu()
        cam = nn.functional.interpolate(cam, (224, 224), mode="bilinear", align_corners=False)
        return score.detach().sigmoid().item(), (cam / cam.max().clamp_min(1e-9)).detach().cpu().squeeze()
    finally:
        hook.remove()


def compare(folder, destination):
    """Fixed ten epochs per fold. No threshold or epoch selection on held-out images."""
    folder, destination = Path(folder), Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    frame = pd.read_csv(folder / "folds.csv")
    if (frame.groupby("component").fold.nunique().max() != 1 or frame.sha256.duplicated().any()
            or frame.isna().any().any() or set(frame.fold) != {0, 1, 2}
            or set(frame.target) != {"Visible", "Not-visible"}):
        raise ValueError("Invalid fold manifest")
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = build().to(device)
    # Compute fixed ImageNet features once. Batch normalization stays frozen.
    net.fc = nn.Identity()
    embeddings, batch = [], []
    with ZipFile(folder / "train.zip") as train, ZipFile(folder / "test.zip") as test, torch.no_grad():
        for i, row in enumerate(frame.itertuples()):
            raw = {"train": train, "test": test}[row.origin].read(row.path)
            if hashlib.sha256(raw).hexdigest() != row.sha256:
                raise ValueError("Image checksum mismatch")
            batch.append(tensor(raw))
            if len(batch) == 16 or i == len(frame) - 1:
                embeddings.append(net(torch.stack(batch).to(device)))
                batch.clear()
    x = torch.cat(embeddings)
    y = torch.tensor((frame.target == "Visible").values, dtype=torch.float32, device=device)
    frame["probability"] = float("nan")
    for fold in range(3):
        held = torch.tensor((frame.fold == fold).values, device=device)
        features, labels = x[~held], y[~held]
        if labels.unique().numel() != 2:
            raise ValueError("Training requires both classes")
        net.fc = nn.Linear(x.shape[1], 1).to(device)
        opt = torch.optim.Adam(net.fc.parameters(), lr=.001)
        loss = nn.BCEWithLogitsLoss(pos_weight=(1-labels).sum()/labels.sum())
        for _ in range(10):
            for ids in torch.randperm(len(labels), device=device).split(16):
                opt.zero_grad()
                loss(net.fc(features[ids]).flatten(), labels[ids]).backward()
                opt.step()
        with torch.no_grad():
            frame.loc[frame.fold == fold, "probability"] = net.fc(x[held]).flatten().sigmoid().cpu().numpy()
        torch.save(net.state_dict(), destination / f"fold-{fold}.pt")
    frame[["row", "fold", "target", "probability"]].to_csv(destination / "oof.csv", index=False)
    return frame
