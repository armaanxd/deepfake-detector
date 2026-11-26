import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1] / "app"))
import app  # noqa: E402


class _Probe:
    def predict_proba(self, X):
        return np.tile([0.2, 0.8], (len(X), 1))


@pytest.fixture(autouse=True)
def stub(monkeypatch):
    monkeypatch.setattr(app, "_load", lambda: ("m", "t", _Probe()))
    monkeypatch.setattr(app, "extract_features", lambda items, m, t: np.zeros((len(items), 4), np.float32))


def test_predict_returns_probs():
    out = app.predict(Image.new("RGB", (300, 400)))
    assert set(out) == {"AI-generated", "Real"}
    assert sum(out.values()) == pytest.approx(1, abs=1e-6)
    assert out["AI-generated"] == pytest.approx(0.8)


def test_predict_rgba_and_tiny():
    app.predict(Image.new("RGBA", (50, 50)))


def test_predict_none_returns_empty(monkeypatch):
    monkeypatch.setattr(app, "_load", lambda: pytest.fail("loaded CLIP"))
    assert app.predict(None) == {}
