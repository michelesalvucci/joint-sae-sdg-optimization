from pathlib import Path
import sys

from . import plot_results

sys.path.append(str(Path(__file__).resolve().parent))
from parameters import PLOT_DIR
from entity.configuration_set import ConfigurationSet


class ChartTracker:

    tracking: dict[str, list]

    def __init__(self, surrogate_models, population, initial_pf, *, initial_fe: int | None = None,
                 bar_A: float | None = None, bar_C: float | None = None, bar_T: float | None = None):
        # ── initialise tracking for end-of-run charts ────────────────────────────
        _rmse_acc0, _rmse_run0, _rmse_cost0, *_ = surrogate_models.get_rmse()
        _pop_acc0  = [ind.accuracy for ind in population]
        _pop_run0  = [ind.runtime  for ind in population]
        _pop_cost0 = [ind.cost     for ind in population]
        _pf_acc0   = [ind.accuracy for ind in initial_pf]
        _pf_run0   = [ind.runtime  for ind in initial_pf]
        _pf_cost0  = [ind.cost     for ind in initial_pf]
        _fe0 = int(len(population) if initial_fe is None else initial_fe)
        self._gen_counter: int = 0
        self.tracking: dict = {
            "fe":              [_fe0],
            "gen":             [0],
            "rmse_acc":        [_rmse_acc0],
            "rmse_run":        [_rmse_run0],
            "rmse_cost":       [_rmse_cost0],
            # Convenience series for plotting runtime error on a comparable scale:
            # rmse_run is in log1p(runtime) space; exp(rmse_run)-1 is a
            # multiplicative relative error (≈ percentage / 100).
            # "rmse_run_rel":    [float(math.expm1(max(0.0, _rmse_run0)))],
            "pop_acc":         [self._mmm(_pop_acc0)],
            "pop_run":         [self._mmm(_pop_run0)],
            "pop_cost":        [self._mmm(_pop_cost0)],
            "arc_acc":         [self._mmm(_pop_acc0)],   # archive = population at initial design
            "arc_run":         [self._mmm(_pop_run0)],
            "arc_cost":        [self._mmm(_pop_cost0)],
            "pf_acc":          [self._mmm(_pf_acc0)],   # pareto front = population at initial design
            "pf_run":          [self._mmm(_pf_run0)],
            "pf_cost":         [self._mmm(_pf_cost0)],
            "pop_cv":          [self._mmm([ind.config.constraint_violations_score() + ind.get_cost_violation() + ind.get_accuracy_violation() for ind in population])],
            "p_i":             [0.0],  # will be updated in record_metrics()
            "tau_acc":         [float("nan")],
            "tau_run":         [float("nan")],
            "tau":             [float("nan")],
            # real-evaluated candidates objective stats
            "cand_acc":        [],
            "cand_run":        [],
            "cand_cost":       [],
            "cand_count":      [],
            # real-run cost tracking (GA phase only)
            "batch_cost":      [],  # cost of each real-eval batch
            "cumulative_cost": [],  # running total (GA real runs only)
            "_cumcost_acc":    0.0, # internal accumulator
            # objective constraints (for plotting)
            "bar_A":           bar_A,
            "bar_C":           bar_C,
            "bar_T":           bar_T,
        }

    def record_metrics(self, fe, surrogate_models, population, archive, pareto_front, *, batch_cost: float = 0.0, candidates: list = None, P_0: float, FE: int):
        _rmse_a, _rmse_r, _rmse_c, *_ = surrogate_models.get_rmse()
        self._gen_counter += 1
        self.tracking["fe"].append(fe)
        self.tracking["gen"].append(self._gen_counter)
        self.tracking["rmse_acc"].append(_rmse_a)
        self.tracking["rmse_run"].append(_rmse_r)
        self.tracking["rmse_cost"].append(_rmse_c)
        # self.tracking["rmse_run_rel"].append(float(math.expm1(max(0.0, _rmse_r))))
        self.tracking["pop_acc"].append(self._mmm([i.accuracy for i in population]))
        self.tracking["pop_run"].append(self._mmm([i.runtime  for i in population]))
        self.tracking["pop_cost"].append(self._mmm([i.cost     for i in population]))
        self.tracking["arc_acc"].append(self._mmm([i.accuracy for i in archive]))
        self.tracking["arc_run"].append(self._mmm([i.runtime  for i in archive]))
        self.tracking["arc_cost"].append(self._mmm([i.cost     for i in archive]))
        self.tracking["pf_acc"].append(self._mmm([i.accuracy for i in pareto_front]))
        self.tracking["pf_run"].append(self._mmm([i.runtime  for i in pareto_front]))
        self.tracking["pf_cost"].append(self._mmm([i.cost     for i in pareto_front]))
        self.tracking["pop_cv"].append(self._mmm([i.config.constraint_violations_score() + i.get_cost_violation() + i.get_accuracy_violation() for i in population]))
        if self.tracking.get("p_i") is None:
            self.tracking["p_i"] = [0.0]
        self.tracking["p_i"].append(P_0 * (fe / FE))
        # real-evaluated candidates stats
        _nan3 = (float("nan"), float("nan"), float("nan"))
        if candidates:
            self.tracking["cand_acc"].append(self._mmm([i.accuracy for i in candidates]))
            self.tracking["cand_run"].append(self._mmm([i.runtime  for i in candidates]))
            self.tracking["cand_cost"].append(self._mmm([i.cost     for i in candidates]))
            self.tracking["cand_count"].append(len(candidates))
        else:
            self.tracking["cand_acc"].append(_nan3)
            self.tracking["cand_run"].append(_nan3)
            self.tracking["cand_cost"].append(_nan3)
            self.tracking["cand_count"].append(0)
        # real-run cost tracking
        self.tracking["batch_cost"].append(batch_cost)
        self.tracking["_cumcost_acc"] += batch_cost
        self.tracking["cumulative_cost"].append(self.tracking["_cumcost_acc"])

    def plot_all(self) -> None:
        plot_results.plot_all(self.tracking, out_dir=str(PLOT_DIR))

    def plot_top_distributions(self, pareto_front: list, config_cls: type[ConfigurationSet]) -> None:
        """Plot the parameter value distribution among the top-N archive individuals."""
        plot_results.plot_parameter_distributions(pareto_front, config_cls, out_dir=str(PLOT_DIR))

    def _mmm(self, vals: list[float]) -> tuple[float, float, float]:
        """Return (min, mean, max) for a non-empty list, else (0, 0, 0)."""
        return (min(vals), sum(vals) / len(vals), max(vals)) if vals else (0.0, 0.0, 0.0)
