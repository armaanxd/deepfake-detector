import numpy as np
import open_clip
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_clip(model_name="ViT-L-14", pretrained="openai", device=None):
    device = device or pick_device()
    model, _, transform = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, force_quick_gelu=pretrained == "openai")
    return model.to(device).eval(), transform


def extract_features(items, model, transform, batch_size=64, device=None):
    device = device or next(model.parameters()).device
    out = []
    with torch.no_grad():
        for i in range(0, len(items), batch_size):
            batch = torch.stack([transform((p if isinstance(p, Image.Image) else Image.open(p)).convert("RGB")) for p in items[i:i + batch_size]])
            f = model.encode_image(batch.to(device)).float()
            out.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
            if (i // batch_size) % 10 == 0:
                print(f"extract_features {min(i + batch_size, len(items))}/{len(items)}", flush=True)
    return np.concatenate(out).astype(np.float32)


def fit_probe(X_tr, y_tr, X_val, y_val, Cs=(0.01, 0.1, 1.0, 10.0)):
    best, best_auc = None, -1.0
    for C in Cs:
        clf = LogisticRegression(C=C, max_iter=5000).fit(X_tr, y_tr)
        auc = roc_auc_score(y_val, clf.predict_proba(X_val)[:, 1])
        if auc > best_auc:
            best, best_auc = clf, auc
    return best


def score(probe, X):
    return probe.predict_proba(X)[:, 1]
