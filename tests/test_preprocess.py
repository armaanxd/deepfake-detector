import random

import numpy as np
from PIL import Image

from detector.preprocess import _jpeg, format_match, preprocess, standardize


def _img(w, h, mode="RGB"):
    a = np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)
    return Image.fromarray(a).convert(mode)


def _diff(a, b):
    return np.abs(np.asarray(a, float) - np.asarray(b, float)).mean()


def test_standardize_shape_and_mode():
    out = standardize(_img(640, 480))
    assert out.size == (224, 224) and out.mode == "RGB"


def test_standardize_handles_modes():
    for mode in ["L", "RGBA", "P", "CMYK"]:
        assert standardize(_img(300, 200, mode)).mode == "RGB"


def test_standardize_small_image():
    assert standardize(_img(128, 128)).size == (224, 224)


def test_standardize_is_jpeg_q95():
    # 256x256 noise: standardize is just a 224 center crop + JPEG q95.
    # Without the JPEG step the output is raw noise, which re-encodes with a larger error.
    img = _img(256, 256)
    out = standardize(img)
    raw = img.crop((16, 16, 240, 240))
    assert _diff(out, _jpeg(out, 95)) < 0.8 * _diff(raw, _jpeg(raw, 95))
    assert _diff(out, raw) > 0


def test_format_match_keeps_size():
    img = _img(512, 512)
    out = format_match(img, random.Random(0))
    assert out.size == (512, 512) and _diff(img, out) > 0


def test_format_match_quality_range_seeded():
    img = _img(256, 256)
    a = format_match(img, random.Random(1))
    b = format_match(img, random.Random(1))
    assert _diff(a, b) == 0
    assert any(_diff(a, _jpeg(img, q)) == 0 for q in range(75, 96))


def test_preprocess_real_skips_format_match():
    img = _img(400, 400)
    out = preprocess(img, False, True, random.Random(0))
    assert _diff(out, standardize(img)) == 0
    assert _diff(preprocess(img, True, True, random.Random(0)), standardize(img)) > 0
    assert _diff(preprocess(img, True, False, random.Random(0)), standardize(img)) == 0
