from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DATA_FILE = Path(__file__).parent.parent.parent / "logs" / "final_results" / "final_pareto_front.csv"


# def confidence_interval_95(data: pd.Series) -> tuple[float, float, float, float, float]:
#     """Return (mean, std, se, lower, upper) for a 95% t-based CI."""
#     n = len(data)
#     mean = data.mean()
#     std = data.std(ddof=1)
#     se = stats.sem(data)
#     t_crit = stats.t.ppf(0.975, df=n - 1)
#     margin = t_crit * se
#     return mean, std, se, mean - margin, mean + margin

def confidence_interval(data: list[float], confidence: float = 0.95) -> tuple[float, float]:
    """
    Calculate the confidence interval for a list of float values.

    :param data: List of float values.
    :param confidence: Confidence level (default is 0.95 for 95% confidence).
    :return: A tuple containing the lower and upper bounds of the confidence interval.
    """
    n = len(data)
    mean = np.mean(data)
    sem = stats.sem(data)  # Standard error of the mean
    h = sem * stats.t.ppf((1 + confidence) / 2, n - 1)  # Margin of error

    return mean - h, mean + h

def main() -> None:
    df = pd.read_csv(DATA_FILE)

    fields = ["accuracy", "runtime", "cost"]
    confidence = 0.95
    print(f"95% Confidence Intervals (t-distribution, n={len(df)})\n")
    print(f"{'Field':<12} {'Mean':>10} {'Std':>10} {'SE':>10} {'CI Lower':>12} {'CI Upper':>12}")
    print("-" * 68)

    for field in fields:
        lower, upper = confidence_interval(df[field], confidence)
        mean = df[field].mean()
        std = df[field].std(ddof=1)
        se = stats.sem(df[field])
        print(f"{field:<12} {mean:>10.4f} {std:>10.4f} {se:>10.4f} {lower:>12.4f} {upper:>12.4f}")


if __name__ == "__main__":
    main()
