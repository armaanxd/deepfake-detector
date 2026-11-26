import numpy as np
import pytest
from PIL import Image
from sklearn.metrics import roc_auc_score

from detector.clip_probe import extract_features, fit_probe, load_clip, score


def _blobs(n, seed):
    r = np.random.default_rng(seed)
    X = np.vstack([r.normal(-2, 1, (n, 8)), r.normal(2, 1, (n, 8))])
    return X, np.array([0] * n + [1] * n)


def test_fit_probe_separable():
    Xt, yt = _blobs(100, 0)
    Xv, yv = _blobs(50, 1)
    probe = fit_probe(Xt, yt, Xv, yv)
    assert roc_auc_score(yv, score(probe, Xv)) > 0.99


def test_fit_probe_picks_best_C():
    Xt, yt = _blobs(100, 0)
    Xv, yv = _blobs(50, 1)
    Cs = (0.01, 0.1, 1.0, 10.0)
    assert fit_probe(Xt, yt, Xv, yv, Cs=Cs).C in Cs


@pytest.mark.slow
def test_extract_features_shape_norm(tmp_path):
    paths = []
    for i in range(3):
        p = tmp_path / f"{i}.png"
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(p)
        paths.append(str(p))
    model, tf = load_clip("ViT-B-32", "openai")
    F = extract_features(paths, model, tf, batch_size=2)
    assert F.shape == (3, 512) and F.dtype == np.float32
    assert np.allclose(np.linalg.norm(F, axis=1), 1, atol=1e-4)


def test_extract_features_accepts_pil():
    import torch

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def encode_image(self, x):
            return x.flatten(1)[:, :4] + 1

    tf = lambda im: torch.tensor(np.asarray(im, dtype=np.float32)).permute(2, 0, 1)[:, :2, :2]  # noqa: E731
    F = extract_features([Image.new("RGBA", (4, 4), (1, 2, 3, 0))], M(), tf)
    assert F.shape == (1, 4) and np.allclose(np.linalg.norm(F, axis=1), 1)
