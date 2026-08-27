from pathlib import Path

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

DATA_PATH = Path(__file__).resolve().parent.parent.parent.parent / "results" / "R1" / "lhs_samples.csv"


def plot_trade_off_pairplot(data_path: str = DATA_PATH) -> None:
    """Generate and save a pair-plot visualising the Accuracy-Runtime-Cost trade-off.

    Reads an LHS-sampled CSV file, filters it to feasible configurations, and
    produces a Seaborn pair-plot with KDE plots on the diagonal and scatter
    plots (semi-transparent) on the off-diagonal panels.
    """
    df = pd.read_csv(data_path)

    # Keep only feasible samples with valid metric values
    df = df[df["feasible"] == True][["accuracy", "runtime", "cost"]].dropna()

    pair_grid = sns.pairplot(df, diag_kind="kde", plot_kws={"alpha": 0.5})
    pair_grid.figure.suptitle("Trade-off: Accuracy vs Runtime vs Cost", y=1.02)

    plt.tight_layout()

    # Resolve output directory relative to the repository root
    out_dir = Path(__file__).resolve().parent.parent.parent.parent / "logs" / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "trade_off_pairplot.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    plot_trade_off_pairplot()
