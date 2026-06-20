import os

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

CSV_PATH = os.path.join(os.path.dirname(__file__), "data", "cost_estimate.csv")
COL_PRED = "cost_estimate"
COL_GT   = "cost_GT"

df = pd.read_csv(CSV_PATH, sep=";").dropna(subset=[COL_PRED, COL_GT])

y_true = df[COL_GT]
y_pred = df[COL_PRED]

mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
rho, pvalue_s = spearmanr(y_true, y_pred)
tau, pvalue_k = kendalltau(y_true, y_pred)

print(f"MAPE:               {mape:.2f} %")
print(f"Spearman rank corr: {rho:.4f}  (p={pvalue_s:.4f})")
print(f"Kendall rank corr:  {tau:.4f}  (p={pvalue_k:.4f})")

