from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestRegressor

import sys
sys.path.append(str(Path(__file__).resolve().parent))
from entity.configuration_set import ConfigurationSet
from generation_manager import Individual

K = 100   # k: number of CARTs, as in Gu et al. (2022, p. 2706)
# Splitting tolerance factors (min_impurity_decrease = T_* * σ²), as in Gu et al (2022, p. 2706)
T_ACC = 1e-4
T_RUN = 1e-4 # Runtime tends to have higher variance (even in log1p space), so using the same T for both targets can underfit the runtime forest.
T_COST = 2.5e-5#2.5e-5


class SurrogateModel:
    """
        Surrogate model composed of three Random Forests:
      - one predicting *accuracy*  (mAP-like metric, [0, 1])
      - one predicting *runtime*   (wall-clock seconds)
      - one predicting *cost*      (USD)
    """

    def __init__(self, random_state) -> None:
        self._rf_accuracy = RandomForestRegressor(
            n_estimators=K,
            random_state=random_state,
        )
        self._rf_runtime = RandomForestRegressor(
            n_estimators=K,
            oob_score=True,   # add this
            random_state=random_state,
        )
        self._rf_cost = RandomForestRegressor(
            n_estimators=K,
            random_state=random_state,
        )

        self._X: list[list[float]] = []
        self._y_accuracy: list[float] = []
        self._y_runtime: list[float] = []
        self._y_cost: list[float] = []
        self._is_trained: bool = False
        self._surrogate_eval_count: int = 0

    @property
    def surrogate_eval_count(self) -> int:
        """Total number of configurations evaluated by the surrogate (predict calls)."""
        return self._surrogate_eval_count

    def initial_design(self, individuals: list[Individual]) -> None:
        self._X = []
        self._y_accuracy = []
        self._y_runtime = []
        self._y_cost = []

        for ind in individuals:
            self._X.append(self._config_to_features(ind.config))
            self._y_accuracy.append(ind.accuracy)
            self._y_runtime.append(ind.runtime)
            self._y_cost.append(ind.cost)

        self._fit()

    def retrain(self, individuals: list[Individual]) -> None:
        for ind in individuals:
            self._X.append(self._config_to_features(ind.config))
            self._y_accuracy.append(ind.accuracy)
            self._y_runtime.append(ind.runtime)
            self._y_cost.append(ind.cost)

        self._fit()

    def predict_accuracy(self, configuration: ConfigurationSet) -> float:
        self._check_trained()
        self._surrogate_eval_count += 1
        x = np.array([self._config_to_features(configuration)])
        return float(self._rf_accuracy.predict(x)[0])

    def predict_runtime(self, configuration: ConfigurationSet) -> float:
        self._check_trained()
        x = np.array([self._config_to_features(configuration)])
        pred = float(self._rf_runtime.predict(x)[0])
        return float(max(0.0, np.expm1(pred)))

    def predict_cost(self, configuration: ConfigurationSet) -> float:
        self._check_trained()
        x = np.array([self._config_to_features(configuration)])
        # Runtime forest predicts in log1p space; reuse that prediction as the
        # extra feature fed to the cost forest (mirrors the training augmentation).
        pred_run_log = float(self._rf_runtime.predict(x)[0])
        x_cost = np.hstack([x, [[pred_run_log]]])
        pred = float(self._rf_cost.predict(x_cost)[0])
        return float(max(0.0, np.expm1(pred)))

    def get_rmse(self) -> tuple[float, float, float, float, float]:
        self._check_trained()
        X        = np.array(self._X)
        y_acc    = np.array(self._y_accuracy)
        y_run    = np.array(self._y_runtime)
        y_cost   = np.array(self._y_cost)
        pred_acc = self._rf_accuracy.predict(X)
        pred_run = self._rf_runtime.predict(X)
        X_cost = np.column_stack([X, np.log1p(np.maximum(0.0, y_run))])
        pred_cost = self._rf_cost.predict(X_cost)
        rmse_acc = float(np.sqrt(np.mean((pred_acc - y_acc) ** 2)))
        y_run_t = np.log1p(np.maximum(0.0, y_run))
        rmse_run_log = float(np.sqrt(np.mean((pred_run - y_run_t) ** 2)))
        y_cost_t = np.log1p(np.maximum(0.0, y_cost))
        rmse_cost_log = float(np.sqrt(np.mean((pred_cost - y_cost_t) ** 2)))
        # Original-space RMSE: back-transform log1p predictions via expm1
        rmse_run_orig = float(np.sqrt(np.mean((np.expm1(np.maximum(0.0, pred_run)) - y_run) ** 2)))
        rmse_cost_orig = float(np.sqrt(np.mean((np.expm1(np.maximum(0.0, pred_cost)) - y_cost) ** 2)))
        return rmse_acc, rmse_run_log, rmse_cost_log, rmse_run_orig, rmse_cost_orig

    def _fit(self) -> None:
        X = np.array(self._X)
        y_acc = np.array(self._y_accuracy)
        y_run = np.array(self._y_runtime)
        y_cost = np.array(self._y_cost)

        # Splitting tolerance (min_impurity_decrease)
        t_acc = T_ACC * float(np.var(y_acc))  # t = T * σ²
        y_run_t = np.log1p(np.maximum(0.0, y_run))
        t_run = T_RUN * float(np.var(y_run_t))  # t = T * σ²
        y_cost_t = np.log1p(np.maximum(0.0, y_cost))
        t_cost = T_COST * float(np.var(y_cost_t))  # t = T * σ²

        self._rf_accuracy.set_params(min_impurity_decrease=t_acc)
        self._rf_runtime.set_params(min_impurity_decrease=t_run)
        self._rf_cost.set_params(min_impurity_decrease=t_cost)

        self._rf_accuracy.fit(X, y_acc)
        self._rf_runtime.fit(X, y_run_t)
        # Augment cost features with log1p(runtime): cost is analytically linear in
        # runtime, so including it collapses most of the residual variance and lets
        # the forest focus on the non-linear remainder (storage, etc.).
        # At prediction time we substitute the surrogate runtime prediction.
        X_cost = np.column_stack([X, y_run_t])
        self._rf_cost.fit(X_cost, y_cost_t)
        self._is_trained = True
        print("Runtime OOB R²:", self._rf_runtime.oob_score_)

    def _check_trained(self) -> None:
        if not self._is_trained:
            raise RuntimeError(
                "The surrogate has not been trained yet. Call initial_design first."
            )
        
    def _config_to_features(self, cfg: ConfigurationSet) -> list[float]:
        cfg_cls = type(cfg)

        # One-hot-encoding of not-ordered categorical variables
        sched_oh = [0.0, 0.0, 0.0, 0.0]
        sched_oh[ConfigurationSet._SCHED_STR_TO_IDX[cfg.get_scheduler()]] = 1.0

        # Integer encoding of ordered categorical variables
        num_inference_steps_idx = cfg_cls._num_inference_steps_values.index(cfg.get_num_inference_steps())
        resolution_idx = cfg_cls._resolution_values.index(cfg.get_resolution())
        num_generated_images_idx = cfg_cls._num_generated_images_values.index(cfg.get_num_generated_images())

        gen_vcpus_idx = cfg_cls._generator_vcpus_values.index(cfg._generator_vcpus)
        gen_gpu_oh = [0.0] * len(cfg_cls._generator_gpu_type)
        gen_gpu_oh[cfg._generator_gpu_type] = 1.0

        eval_vcpus_idx = cfg_cls._evaluator_vcpus_values.index(cfg._evaluator_vcpus)
        eval_gpu_oh = [0.0] * len(cfg_cls._evaluator_gpu_type)
        eval_gpu_oh[cfg._evaluator_gpu_type] = 1.0

        compute_units_idx = cfg_cls._compute_values.index(cfg.get_compute_units())

        storage_oh = [0.0, 0.0, 0.0, 0.0]
        storage_oh[cfg_cls._STORAGE_TYPE_STR_TO_IDX[cfg.get_storage_type()]] = 1.0

        return [
            float(num_inference_steps_idx),
            float(resolution_idx),
            *sched_oh,
            float(gen_vcpus_idx),
            *gen_gpu_oh,
            float(eval_vcpus_idx),
            *eval_gpu_oh,
            float(compute_units_idx),
            *storage_oh,
            float(num_generated_images_idx),
        ]

    def init_design_check_overfitting(self, individuals: list[Individual], test_random_state=234123, test_size=0.2) -> None:
        """Train on 80 % of individuals, score on the held-out 20 % to check overfitting."""
        from sklearn.model_selection import train_test_split

        all_X = [self._config_to_features(ind.config) for ind in individuals]
        all_y_acc   = [ind.accuracy     for ind in individuals]
        all_y_run   = [ind.runtime      for ind in individuals]
        all_y_cost  = [ind.cost         for ind in individuals]

        (X_tr, X_te,
         y_acc_tr, y_acc_te,
         y_run_tr, y_run_te,
         y_cost_tr, y_cost_te) = train_test_split(all_X, all_y_acc, all_y_run, all_y_cost, test_size=test_size, random_state=test_random_state)

        # Store only the training split so _fit() uses it
        self._X             = X_tr
        self._y_accuracy    = y_acc_tr
        self._y_runtime     = y_run_tr
        self._y_cost        = y_cost_tr
        self._fit()

        def _rmse_split(X, y_acc, y_run, y_cost, label: str) -> tuple[float, float, float]:
            from scipy.stats import kendalltau
            X_arr     = np.array(X)
            y_acc_a   = np.array(y_acc)
            y_run_t   = np.log1p(np.maximum(0.0, np.array(y_run)))
            y_cost_t  = np.log1p(np.maximum(0.0, np.array(y_cost)))

            pred_acc  = self._rf_accuracy.predict(X_arr)
            pred_run  = self._rf_runtime.predict(X_arr)
            X_cost    = np.column_stack([X_arr, pred_run])
            pred_cost = self._rf_cost.predict(X_cost)

            rmse_acc  = float(np.sqrt(np.mean((pred_acc  - y_acc_a)  ** 2)))
            rmse_run  = float(np.sqrt(np.mean((pred_run  - y_run_t)  ** 2)))
            rmse_cost = float(np.sqrt(np.mean((pred_cost - y_cost_t) ** 2)))
            print(f"[{label:5s}] RMSE  acc={rmse_acc:.4f}  runtime(log)={rmse_run:.4f}  cost(log)={rmse_cost:.4f}")

            tau_acc,  pval_acc = kendalltau(y_acc_a, pred_acc)
            tau_run,  pval_run = kendalltau(y_run_t, pred_run)
            tau_cost, pval_cost = kendalltau(y_cost_t, pred_cost)
            # print(f"[{label:5s}] Kendall τ  acc={tau_acc:.4f}  runtime(log)={tau_run:.4f}  cost(log)={tau_cost:.4f}")

            # print(f"  {'#':>3}  {'acc_true':>10} {'acc_pred':>10}  "
            #         f"{'run_true(log)':>13} {'run_pred(log)':>13}  "
            #         f"{'cost_true(log)':>14} {'cost_pred(log)':>14}")
            # for i in range(len(y_acc_a)):
            #     print(f"  {i:>3}  {y_acc_a[i]:>10.4f} {pred_acc[i]:>10.4f}  "
            #             f"{y_run_t[i]:>13.4f} {pred_run[i]:>13.4f}  "
            #             f"{y_cost_t[i]:>14.4f} {pred_cost[i]:>14.4f}")

            return tau_acc, pval_acc, tau_run, pval_run, tau_cost, pval_cost

        print(f"Train size: {len(X_tr)}   Test size: {len(X_te)}")
        _rmse_split(X_tr, y_acc_tr, y_run_tr, y_cost_tr, "TRAIN")
        return _rmse_split(X_te, y_acc_te, y_run_te, y_cost_te, "TEST ")