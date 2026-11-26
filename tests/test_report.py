import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_report", ROOT / "scripts/make_report.py")
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)


def test_results_table_on_real_metrics():
    a = pd.read_csv(ROOT / "results/metrics_A.csv")
    b = pd.read_csv(ROOT / "results/metrics_B_match.csv")
    t = mr.results_table(a, b)
    assert len(t) == 8
    for m in ("auc", "ap", "acc"):
        assert f"A_{m}" in t.columns and f"B_{m}" in t.columns
