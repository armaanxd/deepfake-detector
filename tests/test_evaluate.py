import numpy as np
import pandas as pd

from detector.data import GENERATORS
from detector.evaluate import metrics_by_generator, plot_grouped, save_error_grid, top_confident_errors


def _df():
    rows = []
    for i in range(10):
        rows.append(("p", i % 2, "sd14", 0.9 if i % 2 else 0.1))
        rows.append(("p", i % 2, "adm", 0.5))
    return pd.DataFrame(rows, columns=["path", "label", "generator", "score"])


def test_metrics_perfect_and_chance():
    m = metrics_by_generator(_df()).set_index("generator")
    assert m.loc["sd14", "auc"] == 1 and m.loc["sd14", "acc_at_05"] == 1
    assert m.loc["adm", "auc"] == 0.5


def test_acc_uses_fixed_threshold():
    df = pd.DataFrame({"path": "p", "label": [1, 1, 0], "generator": "sd14", "score": [0.4, 0.4, 0.1]})
    df = df[df.label == 1]
    assert metrics_by_generator(df)["acc_at_05"].iloc[0] == 0.0


def test_metrics_order_and_single_class():
    df = _df().iloc[::-1]
    m = metrics_by_generator(df)
    assert list(m.generator) == [g for g in GENERATORS if g in set(df.generator)]
    one = metrics_by_generator(df[df.label == 1])
    assert np.isnan(one.auc).all()


def test_top_confident_errors():
    df = pd.DataFrame({"path": list("abcd"), "label": [1, 0, 1, 0], "generator": "sd14",
                       "score": [0.1, 0.7, 0.9, 0.2]})
    e = top_confident_errors(df, k=1)
    assert list(e.path) == ["a"]
    assert len(top_confident_errors(df)) == 2


def test_plot_writes_file(tmp_path):
    m = metrics_by_generator(_df())
    out = tmp_path / "c.png"
    plot_grouped({"A": m, "B": m}, "auc", out)
    assert out.stat().st_size > 0


def test_error_grid(tmp_path):
    from PIL import Image
    p = tmp_path / "i.jpg"
    Image.new("RGB", (224, 224)).save(p)
    e = pd.DataFrame({"path": [str(p)] * 3, "label": 1, "generator": "adm", "score": 0.1})
    save_error_grid(e, tmp_path / "g.png", cols=2)
    assert (tmp_path / "g.png").stat().st_size > 0
