"""Turn the results CSVs into charts, error grids, a demo preview and a markdown table."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from detector.evaluate import plot_grouped, save_error_grid, top_confident_errors

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def results_table(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    cols = {"auc": "auc", "ap": "ap", "acc_at_05": "acc"}
    a = a.set_index("generator")[list(cols)].rename(columns=lambda c: f"A_{cols[c]}")
    b = b.set_index("generator")[list(cols)].rename(columns=lambda c: f"B_{cols[c]}")
    return a.join(b)[[f"{m}_{k}" for k in ("auc", "ap", "acc") for m in "AB"]].reset_index()


def demo_preview(s: pd.DataFrame, out: Path) -> None:
    # Deterministic picks from cached B scores.
    picks = [
        ("sd14 fake, caught", s[(s.generator == "sd14") & (s.label == 1)].nlargest(1, "score")),
        ("real, correct", s[s.label == 0].nsmallest(1, "score")),
        ("midjourney fake, caught", s[(s.generator == "midjourney") & (s.label == 1)].nlargest(1, "score")),
        ("biggan fake, missed", s[(s.generator == "biggan") & (s.label == 1)].nsmallest(1, "score")),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.2))
    for ax, (name, d) in zip(axes, picks):
        r = d.iloc[0]
        ax.imshow(Image.open(ROOT / r.path))
        ax.set_title(f"{name}\ntrue: {'fake' if r.label else 'real'} | P(fake)={r.score:.2f}", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    a, b = pd.read_csv(R / "metrics_A.csv"), pd.read_csv(R / "metrics_B_match.csv")
    (R / "charts").mkdir(exist_ok=True)
    m = {"A: ConvNeXt-Tiny (fine-tuned)": a, "B: CLIP + linear probe": b}
    plot_grouped(m, "auc", R / "charts/auc_A_vs_B.png")
    plot_grouped(m, "acc_at_05", R / "charts/acc_A_vs_B.png")
    for tag in "AB":
        f = "scores_A.csv" if tag == "A" else "scores_B_match.csv"
        save_error_grid(top_confident_errors(pd.read_csv(R / f)), R / f"charts/errors_{tag}.png")
    demo_preview(pd.read_csv(R / "scores_B_match.csv"), R / "charts/demo_preview.png")
    t = results_table(a, b)
    print("| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns))
    for r in t.itertuples(index=False):
        print("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")


if __name__ == "__main__":
    main()
