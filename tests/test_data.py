import logging

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from detector.data import GENERATORS, build_manifest, check_no_leakage, materialize, sha1_file

KW = dict(n_train=3, n_val=2, n_test=2)


def _save(path, seed, fmt):
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.random.default_rng(seed).integers(0, 256, (40, 50, 3), dtype=np.uint8)
    Image.fromarray(a).save(path, fmt)


@pytest.fixture
def raw(tmp_path):
    root, n = tmp_path / "raw", 0
    for g in GENERATORS:
        for split in ("train", "val"):
            if split == "train" and g != "sd14":
                continue
            for cls in ("ai", "nature"):
                for i in range(6 if split == "train" else 3):
                    n += 1
                    _save(root / g / split / cls / f"{i}.{'png' if i % 2 else 'jpg'}", n, "PNG" if i % 2 else "JPEG")
    return root


def test_manifest_splits_and_generators(raw):
    df = build_manifest(raw, **KW)
    assert list(df.columns) == ["path", "label", "generator", "split", "sha1"]
    assert set(df[df.split != "test"].generator) == {"sd14"}
    assert set(df[df.split == "test"].generator) == set(GENERATORS)
    for (s, g), d in df.groupby(["split", "generator"]):
        assert d.label.value_counts().nunique() == 1 and set(d.label) == {0, 1}
    assert (df[df.split == "train"].groupby("label").size() == 3).all()
    assert (df[df.split == "val"].groupby("label").size() == 2).all()


def test_manifest_seeded(raw):
    pd.testing.assert_frame_equal(build_manifest(raw, **KW), build_manifest(raw, **KW))


def test_manifest_short_generator(raw, caplog):
    with caplog.at_level(logging.WARNING):
        df = build_manifest(raw, n_train=3, n_val=2, n_test=5)
    assert (df[(df.split == "test") & (df.generator == "adm")].groupby("label").size() == 3).all()
    assert any("adm" in r.message for r in caplog.records)


def test_leakage_detected_by_content_hash(raw):
    a = raw / "sd14/train/nature/0.jpg"
    b = raw / "adm/val/nature/dup.jpg"
    b.write_bytes(a.read_bytes())
    df = pd.DataFrame({"path": [a, b], "split": ["train", "test"]})
    df["sha1"] = [sha1_file(p) for p in df.path]
    assert df.sha1[0] == df.sha1[1]
    with pytest.raises(ValueError):
        check_no_leakage(df)


def test_manifest_dedups_test_against_train(raw):
    (raw / "adm/val/nature/dup.jpg").write_bytes((raw / "sd14/train/nature/0.jpg").read_bytes())
    df = build_manifest(raw, n_train=6, n_val=0, n_test=10)
    assert not df.path.astype(str).str.endswith("dup.jpg").any()
    check_no_leakage(df)


def test_materialize_skips_corrupt(raw, tmp_path):
    df = build_manifest(raw, **KW)
    bad = df.index[df.split == "test"][0]
    open(df.at[bad, "path"], "wb").write(b"garbage")
    out = materialize(df, tmp_path / "out", match_format=True)
    assert len(out) == len(df) - 1


def test_materialize_outputs_224_jpeg(raw, tmp_path):
    out = materialize(build_manifest(raw, **KW), tmp_path / "out", match_format=False)
    for p in out.path:
        with Image.open(p) as im:
            assert im.format == "JPEG" and im.size == (224, 224) and im.mode == "RGB"
