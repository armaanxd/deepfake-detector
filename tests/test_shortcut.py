import random

import numpy as np
import pandas as pd
from PIL import Image

from detector.preprocess import preprocess
from detector.shortcut import metadata_baseline_auc


def _make(tmp_path, process):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(80):
        fake = i % 2
        w, h = (int(x) for x in rng.integers(200, 400, 2))
        # smooth content: same distribution for both classes, so only format can differ
        img = Image.fromarray(rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)).resize((w, h), Image.BICUBIC)
        if process:
            img = preprocess(img, bool(fake), True, random.Random(i))
            p = tmp_path / f"{i}.jpg"
            img.save(p, "JPEG", quality=95)
        elif fake:
            p = tmp_path / f"{i}.png"
            img.save(p)
        else:
            p = tmp_path / f"{i}.jpg"
            img.save(p, "JPEG", quality=int(rng.integers(75, 96)))
        rows.append({"path": str(p), "label": fake, "split": "train" if (i // 2) % 4 else "test"})
    df = pd.DataFrame(rows)
    return df[df.split == "train"], df[df.split == "test"]


def test_metadata_detects_png_vs_jpeg(tmp_path):
    assert metadata_baseline_auc(*_make(tmp_path, False)) > 0.95


def test_metadata_blind_after_preprocess(tmp_path):
    assert 0.3 < metadata_baseline_auc(*_make(tmp_path, True)) < 0.7
