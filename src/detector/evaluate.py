import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from detector.data import GENERATORS

COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]  # Okabe-Ito


def metrics_by_generator(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for g in GENERATORS:
        d = df[df.generator == g]
        if d.empty:
            continue
        both = d.label.nunique() == 2
        rows.append({
            "generator": g,
            "n": len(d),
            "auc": roc_auc_score(d.label, d.score) if both else float("nan"),
            "ap": average_precision_score(d.label, d.score) if both else float("nan"),
            "acc_at_05": float(((d.score >= 0.5).astype(int) == d.label).mean()),
        })
    return pd.DataFrame(rows, columns=["generator", "n", "auc", "ap", "acc_at_05"])


def plot_grouped(metrics: dict[str, pd.DataFrame], metric: str, out_path: Path) -> None:
    gens = [g for g in GENERATORS if any(g in m.generator.values for m in metrics.values())]
    w = 0.8 / len(metrics)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, (name, m) in enumerate(metrics.items()):
        vals = m.set_index("generator")[metric].reindex(gens)
        ax.bar(np.arange(len(gens)) + i * w, vals, w, label=name, color=COLORS[i % len(COLORS)])
    ax.axhline(0.5, ls="--", color="gray", label="chance")
    ax.set_xticks(np.arange(len(gens)) + w * (len(metrics) - 1) / 2, gens)
    ax.set_ylim(0, 1)
    label = {"auc": "AUC", "ap": "AP", "acc_at_05": "Accuracy at 0.5"}.get(metric, metric.upper())
    ax.set_ylabel(label)
    ax.set_title(f"{label} by generator (trained on sd14)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def top_confident_errors(df: pd.DataFrame, k: int = 20) -> pd.DataFrame:
    wrong = df[(df.score >= 0.5).astype(int) != df.label].copy()
    wrong["conf"] = (wrong.score - 0.5).abs()
    return wrong.sort_values("conf", ascending=False).head(k).drop(columns="conf")


def save_error_grid(err_df: pd.DataFrame, out_path: Path, cols: int = 5) -> None:
    rows = max(1, math.ceil(len(err_df) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.7), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, err_df.itertuples()):
        ax.imshow(Image.open(r.path))
        ax.set_title(f"{r.generator} | {'fake' if r.label else 'real'} | {r.score:.2f}", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
