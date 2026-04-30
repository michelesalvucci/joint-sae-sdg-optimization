import logging
import math
from datetime import datetime
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).resolve().parent))
from generation_manager import Individual


_SRC_DIR = Path(__file__).resolve().parent.parent.parent
_PROJECT_ROOT = _SRC_DIR.parent
_LOGS_DIR = _PROJECT_ROOT / "logs" / "sae_logs"


def _stats_dict(values: list[float]) -> dict:
    """Return {'min', 'mean', 'max'} for a list of floats."""
    if not values:
        return {"min": None, "mean": None, "max": None}
    mn = min(values)
    mx = max(values)
    avg = sum(values) / len(values)
    return {"min": round(mn, 6), "mean": round(avg, 6), "max": round(mx, 6)}


def _ind_dict(ind: Individual) -> dict:
    """Serialise one Individual to a plain dict."""
    cfg = ind.config
    return {
        "config": cfg.encode(),
        "accuracy": round(float(ind.accuracy), 6),
        "runtime":  round(float(ind.runtime),  4),
        "cost":     round(float(ind.cost),      6),
    }


class RunLogger:
    """
    Attach one instance to a ``main()`` run.  Call the ``log_*`` methods at
    the corresponding points in the optimisation loop.
    """

    def __init__(self) -> None:
        _LOGS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._log_path   = _LOGS_DIR / f"run_{ts}.log"
        self._logger = logging.getLogger(f"run_{ts}")
        self._logger.setLevel(logging.DEBUG)
        self._logger.propagate = False

        fh = logging.FileHandler(self._log_path, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s  %(message)s",
                                          datefmt="%Y-%m-%dT%H:%M:%S"))
        self._logger.addHandler(fh)
        self._gen = 0  # internal generation counter, increment with bump_generation()

    # ── pickle support ────────────────────────────────────────────────────────

    def __getstate__(self) -> dict:
        return {"_log_path": self._log_path, "_gen": self._gen}

    def __setstate__(self, state: dict) -> None:
        self._log_path   = state["_log_path"]
        self._gen        = state["_gen"]

        self._logger = logging.getLogger(self._log_path.stem)
        self._logger.setLevel(logging.DEBUG)
        self._logger.propagate = False
        if not self._logger.handlers:
            fh = logging.FileHandler(self._log_path, encoding="utf-8")
            fh.setFormatter(logging.Formatter("%(asctime)s  %(message)s", datefmt="%Y-%m-%dT%H:%M:%S"))
            self._logger.addHandler(fh)

    def info(self, msg: str) -> None:
        self._logger.info(msg)

    def bump_generation(self) -> None:
        """Increment the internal generation counter.  Call once per GA loop iteration."""
        self._gen += 1

    def log_initial_run(self, fe_index: int, ind: "Individual") -> None:
        """Log one real evaluation from the LHS initial design."""
        rec = _ind_dict(ind)
        rec.update({"type": "initial_run", "fe": fe_index})
        self.info(
            f"[initial_run fe={fe_index}] "
            f"acc={ind.accuracy:.4f}  run={ind.runtime:.2f}s  "
            f"cost=${ind.cost:.4f}  cfg={ind.config.encode()}"
        )

    def log_surrogate_predictions(self, fe: int, candidates: list[Individual]) -> None:
        """
        Log the surrogate predictions for the candidate batch *before* the
        real evaluations are performed.
        """
        self.info(
            f"[surrogate_prediction gen={self._gen} fe={fe}] "
            f"batch={len(candidates)}  "
            f"pred_acc={_stats_dict([c.accuracy for c in candidates])}  "
            f"pred_run={_stats_dict([c.runtime for c in candidates])}  "
            f"pred_cost={_stats_dict([c.cost for c in candidates])}"
        )

    def log_required_evaluations(self, candidates: list["Individual"], feasible_count: int):
        print(f"Generated {len(candidates)} promising candidates, and {feasible_count} feasible candidates for real evaluation. Checkpoint saved. Please, perform actual measurement of the selected candidates and then resume with the new checkpoint and the candidates evaluation file.")
        self.info(f"Generated {len(candidates)} promising candidates, and {feasible_count} feasible candidates for real evaluation. Checkpoint saved. Please, perform actual measurement of the selected candidates and then resume with the new checkpoint and the candidates evaluation file.")

    def log_surrogate_accuracy(self, accuracy_rmse: float, runtime_rmse: float, cost_rmse: float) -> None:
        print(f"Surrogate RMSE - Accuracy: {accuracy_rmse:.4f}, Runtime: {runtime_rmse:.4f}, Cost: {cost_rmse:.4f}")
        self.info(f"Surrogate RMSE - Accuracy: {accuracy_rmse:.4f}, Runtime: {runtime_rmse:.4f}, Cost: {cost_rmse:.4f}")

    # ── generation / population stats ─────────────────────────────────────────

    def log_generation_stats(self, fe: int, FE: int, population: list["Individual"], archive: list["Individual"]) -> None:
        """Log population and archive fitness statistics for the current generation."""
        pop_acc  = [i.accuracy for i in population]
        pop_run  = [i.runtime  for i in population]
        pop_cost = [i.cost     for i in population]
        arc_acc  = [i.accuracy for i in archive]
        arc_run  = [i.runtime  for i in archive]
        arc_cost = [i.cost     for i in archive]
        adaptive_P = 0.45 * (fe / FE) # To be kept aligned with the actual adaptive P used in the algorithm
        self.info(
            f"[generation_stats gen={self._gen} fe={fe}] "
            f"pop={len(population)} arc={len(archive)}  "
            f"pop_acc={_stats_dict(pop_acc)}  "
            f"pop_run={_stats_dict(pop_run)}  "
            f"pop_cost={_stats_dict(pop_cost)}  "
            f"arc_acc={_stats_dict(arc_acc)}  "
            f"arc_run={_stats_dict(arc_run)}  "
            f"arc_cost={_stats_dict(arc_cost)}  "
            f"adaptive_P={adaptive_P:.4f}"
        )

    def log_no_candidate_gen(self, fe: int) -> None:
        self.info(
            f"[no_candidate gen={self._gen} fe={fe}] "
        )
        print(f"No promising measurable candidate generated at fe={fe}")
        print("====================================================")

    def log_space_coverage(
        self,
        fe: int,
        total_combinations: int,
        surrogate_evals: int,
    ) -> None:
        """
        Log a snapshot of how much of the search space has been explored:
          - ``total_combinations``  : total distinct configurations in the space
          - ``surrogate_evals``     : cumulative configurations evaluated by the RF
          - ``fe``                  : cumulative configurations tested in real time
        """
        surrogate_pct = 100.0 * surrogate_evals / total_combinations if total_combinations else 0.0
        real_pct      = 100.0 * fe              / total_combinations if total_combinations else 0.0
        self.info(
            f"[space_coverage fe={fe}] "
            f"total_space={total_combinations:,}  "
            f"surrogate_evals={surrogate_evals:,} ({surrogate_pct:.4f}%)  "
            f"real_evals={fe:,} ({real_pct:.6f}%)"
        )

    def log_run_complete(
        self,
        fe: int,
        archive: list["Individual"]
    ) -> None:
        """Log the final state when the budget is exhausted."""
        acc  = [i.accuracy for i in archive]
        run  = [i.runtime  for i in archive]
        cost = [i.cost     for i in archive]
        self.info(
            f"[run_complete] fe={fe}  gens={self._gen}  "
            f"archive={len(archive)}  "
            f"best_acc={acc and max(acc):.4f}  "
            f"best_run={run and min(run):.2f}s  "
            f"best_cost=${cost and min(cost):.4f}"
        )

    def log_top_individuals(
        self,
        archive: list["Individual"],
        n: int = 30,
    ) -> None:
        """Log the top-N archive individuals by accuracy/runt./cost.

        Sorted primarily by descending accuracy, then ascending runtime,
        then ascending cost. Both JSONL and human-readable log are written.
        """
        if not archive:
            return

        sorted_archive = sorted(
            archive,
            key=lambda ind: (-float(ind.accuracy), float(ind.runtime), float(ind.cost)),
        )
        top = sorted_archive[:n]

        for rank, ind in enumerate(top, start=1):
            self.info(
                f"[top_individuals #{rank:02d}] "
                f"ACC={ind.accuracy:.4f}  RUN={ind.runtime:.2f}s  "
                f"COST=${ind.cost:.4f}"
            )

    def log_reference_point(self, state: dict) -> None:
        print("Worst observation during the run: ", state["worst_observation"].config.encode(), " with predicted accuracy ", state["worst_observation"].accuracy, " predicted runtime ", state["worst_observation"].runtime, " and predicted cost ", state["worst_observation"].cost)
        self.info("Worst observation during the run: " + state["worst_observation"].config.encode() + " with predicted accuracy " + str(state["worst_observation"].accuracy) + " predicted runtime " + str(state["worst_observation"].runtime) + " and predicted cost " + str(state["worst_observation"].cost))

    def close(self) -> None:
        """Flush and close both output files."""
        self.info("Logger closed.")
        for h in list(self._logger.handlers):
            h.flush()
            h.close()
            self._logger.removeHandler(h)

    def __enter__(self) -> "RunLogger":
        return self

    def __exit__(self, *_) -> None:
        self.close()
