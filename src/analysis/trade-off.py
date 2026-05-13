from pathlib import Path

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

DATA_PATH = "data/lhs_samples-tmp.csv"

df = pd.read_csv(DATA_PATH)

# Keep only feasible samples with valid metric values
df = df[df["feasible"] == True][["accuracy", "runtime", "cost"]].dropna()

pair_grid = sns.pairplot(df, diag_kind="kde", plot_kws={"alpha": 0.5})
pair_grid.figure.suptitle("Trade-off: Accuracy vs Runtime vs Cost", y=1.02)

plt.tight_layout()
out_dir = Path(__file__).resolve().parent.parent.parent / "logs" / "analysis"
out_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(out_dir / "trade_off_pairplot.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved to {out_dir / 'trade_off_pairplot.png'}")
