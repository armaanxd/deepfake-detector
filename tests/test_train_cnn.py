import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from detector.train_cnn import ImageDataset, build_model, predict_cnn, train


@pytest.fixture
def df(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(16):
        p = tmp_path / f"{i}.jpg"
        Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)).save(p)
        rows.append((str(p), i % 2, "sd14", "train" if i < 8 else "val"))
    return pd.DataFrame(rows, columns=["path", "label", "generator", "split"])


def test_dataset_item_shape(df):
    x, y = ImageDataset(df, train=True)[0]
    assert x.shape == (3, 224, 224) and y in (0.0, 1.0)


def test_train_smoke(df, tmp_path):
    out = train(df, tmp_path / "m.pt", epochs=1, batch_size=4, device="cpu", pretrained=False)
    build_model(False).load_state_dict(torch.load(out))


def test_predict_cnn_range(df, tmp_path):
    out = train(df, tmp_path / "m.pt", epochs=1, batch_size=4, device="cpu", pretrained=False)
    s = predict_cnn(out, df.path.tolist(), batch_size=4, device="cpu")
    assert len(s) == 16 and ((s >= 0) & (s <= 1)).all()


def test_early_stopping(df, tmp_path):
    aucs, snaps = iter([0.6, 0.7, 0.65, 0.64, 0.9]), []

    def fake(model, val, device):
        snaps.append({k: v.clone() for k, v in model.state_dict().items()})
        return next(aucs)

    out = train(df, tmp_path / "m.pt", epochs=10, batch_size=4, patience=2, device="cpu", pretrained=False, eval_fn=fake)
    assert len(snaps) == 4
    best = torch.load(out)
    assert all(torch.equal(best[k], snaps[1][k]) for k in best)
