import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from surrogate_models import SurrogateModel


class LinearModelSurrogate(SurrogateModel):

    def __init__(self, random_state=None) -> None:
        super().__init__(random_state)
        # Replace the RF regressors with LinearRegression so all parent predict/get_rmse
        # methods are reused without modification
        self._rf_accuracy = LinearRegression()
        self._rf_runtime = LinearRegression()
        self._rf_cost = LinearRegression()

    def _fit(self) -> None:
        X = np.array(self._X)
        y_acc = np.array(self._y_accuracy)
        y_run = np.array(self._y_runtime)
        y_cost = np.array(self._y_cost)

        y_run_t = np.log1p(np.maximum(0.0, y_run))
        y_cost_t = np.log1p(np.maximum(0.0, y_cost))

        self._rf_accuracy.fit(X, y_acc)
        self._rf_runtime.fit(X, y_run_t)
        X_cost = np.column_stack([X, y_run_t])
        self._rf_cost.fit(X_cost, y_cost_t)
        self._is_trained = True