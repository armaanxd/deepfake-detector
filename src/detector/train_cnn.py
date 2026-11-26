import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from detector.clip_probe import pick_device

_NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


class ImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, train: bool):
        self.paths, self.labels = df.path.tolist(), df.label.astype(float).tolist()
        aug = [T.RandomHorizontalFlip(), T.RandomResizedCrop(224, scale=(0.8, 1.0))] if train else [T.Resize((224, 224))]
        self.tf = T.Compose(aug + [T.ToTensor(), _NORM])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), float(self.labels[i])


def build_model(pretrained=True) -> nn.Module:
    return timm.create_model("convnext_tiny", pretrained=pretrained, num_classes=1)


def _loader(df, train, bs, device, seed=0):
    g = torch.Generator().manual_seed(seed) if train else None
    return DataLoader(ImageDataset(df, train), batch_size=bs, shuffle=train, num_workers=0, pin_memory=device == "cuda", generator=g)


@torch.no_grad()
def _scores(model, loader, device):
    model.eval()
    return np.concatenate([torch.sigmoid(model(x.to(device)).squeeze(1)).float().cpu().numpy() for x, _ in loader])


def val_auc(model, val_df, device):
    return roc_auc_score(val_df.label, _scores(model, _loader(val_df, False, 64, device), device))


def train(df, out_path: Path, epochs=10, lr=1e-4, batch_size=64, patience=2, device=None, pretrained=True, eval_fn=val_auc, seed=0) -> Path:
    torch.manual_seed(seed)
    device = device or pick_device()
    tr, va = df[df.split == "train"], df[df.split == "val"]
    model = build_model(pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    loader = _loader(tr, True, batch_size, device, seed)
    best, bad = -1.0, 0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.float().to(device)
            opt.zero_grad()
            with torch.autocast(device, enabled=amp):
                loss = loss_fn(model(x).squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        auc = eval_fn(model, va, device)
        print(f"epoch {ep} val_auc {auc:.4f} time {time.time() - t0:.0f}s", flush=True)
        if auc > best:
            best, bad = auc, 0
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), out_path)
        else:
            bad += 1
            if bad >= patience:
                break
    return Path(out_path)


def predict_cnn(model_path: Path, paths: list[str], batch_size=128, device=None) -> np.ndarray:
    device = device or pick_device()
    model = build_model(False)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    df = pd.DataFrame({"path": paths, "label": 0})
    return _scores(model.to(device), _loader(df, False, batch_size, device), device)
