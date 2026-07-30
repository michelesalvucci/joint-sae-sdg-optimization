import os

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

CSV_PATH = os.path.join(os.path.dirname(__file__), "cost_estimate.csv")
COL_PRED = "cost_estimate"
COL_GT   = "cost_GT"


def run_cost_sensitivity_analysis(csv_path: str = CSV_PATH) -> None:
    """Evaluate the accuracy of cost estimates against ground-truth values.

    Loads a semicolon-separated CSV file containing predicted and ground-truth
    costs, then computes and prints three accuracy metrics:

    - MAPE  (Mean Absolute Percentage Error): measures average relative error.
    - Spearman rank correlation: assesses monotonic agreement between rankings.
    - Kendall rank correlation: measures pairwise ranking concordance.
    """
    df = pd.read_csv(csv_path, sep=";").dropna(subset=[COL_PRED, COL_GT])

    y_true = df[COL_GT]
    y_pred = df[COL_PRED]

    # Mean Absolute Percentage Error: lower is better (0 % = perfect)
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)

    # Spearman ρ: rank correlation in [-1, 1]; +1 = perfect monotonic agreement
    rho, pvalue_s = spearmanr(y_true, y_pred)

    # Kendall τ: pairwise concordance in [-1, 1]; +1 = all pairs correctly ordered
    tau, pvalue_k = kendalltau(y_true, y_pred)

    print(f"MAPE:               {mape:.2f} %")
    print(f"Spearman rank corr: {rho:.4f}  (p={pvalue_s:.4f})")
    print(f"Kendall rank corr:  {tau:.4f}  (p={pvalue_k:.4f})")


if __name__ == "__main__":
    run_cost_sensitivity_analysis()

