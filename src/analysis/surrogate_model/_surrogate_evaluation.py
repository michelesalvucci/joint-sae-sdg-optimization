import random
import sys
from pathlib import Path
from typing import Callable

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from sae.generation_manager.generation_manager import Individual
from entity.aws_sdg_configuration_set import AwsSdgConfigurationSet
from entity.sdg_configuration_set import SdgConfigurationSet
from analysis.confidence_intervals import confidence_interval


def _load_population() -> list[Individual]:
    training_data = pd.read_csv(Path(__file__).resolve().parent / "training_data.csv")  # LHS of real case + samples
    population: list[Individual] = []
    for _, row in training_data.iterrows():
        config: SdgConfigurationSet = AwsSdgConfigurationSet(**{k: v for k, v in row.to_dict().items() if k in AwsSdgConfigurationSet.get_dimensions().keys()})
        ind = Individual(config=config, accuracy=row['accuracy'], runtime=row['runtime'], cost=row['cost'])
        if config.compute_feasibility():
            population.append(ind)
    return population


def evaluate_surrogate_rank_correlation(model_class: Callable, model_label: str, seed_label: str, n_runs: int = 82, seed: int = 1987484) -> None:
    random.seed(seed)
    population = _load_population()
    feasible = list(filter(lambda ind: ind.config.compute_feasibility(), population))

    accuracy_taus, accuracy_pvals = [], []
    runtime_taus, runtime_pvals = [], []
    cost_taus, cost_pvals = [], []
    best_surrogate_model = None

    for i in range(n_runs):
        model_seed = random.randint(0, 2**32 - 1)
        split_seed = random.randint(0, 2**32 - 1)
        surrogate_model = model_class(random_state=model_seed)

        tau_acc, pval_acc, tau_run, pval_run, tau_cost, pval_cost = surrogate_model.check_ranking_correlation(
            feasible,
            test_random_state=split_seed,
            test_size=0.20,
        )
        print(
            f"Run {i+1:02d} - {seed_label}: {model_seed} - Split Seed: {split_seed} - "
            f"Kendall's tau: accuracy={tau_acc:.4f} (p={pval_acc:.4f}), "
            f"runtime={tau_run:.4f} (p={pval_run:.4f}), "
            f"cost={tau_cost:.4f} (p={pval_cost:.4f})"
        )

        if best_surrogate_model is None or (
            tau_acc > best_surrogate_model[0]
            and tau_run > best_surrogate_model[1]
            and tau_cost > best_surrogate_model[2]
        ):
            best_surrogate_model = (tau_acc, tau_run, tau_cost, surrogate_model)

        accuracy_taus.append(tau_acc)
        accuracy_pvals.append(pval_acc)
        runtime_taus.append(tau_run)
        runtime_pvals.append(pval_run)
        cost_taus.append(tau_cost)
        cost_pvals.append(pval_cost)

    acc_ci = confidence_interval(accuracy_taus)
    run_ci = confidence_interval(runtime_taus)
    cost_ci = confidence_interval(cost_taus)
    acc_pval_ci = confidence_interval(accuracy_pvals)
    run_pval_ci = confidence_interval(runtime_pvals)
    cost_pval_ci = confidence_interval(cost_pvals)

    print(f"\nConfidence Intervals (95%):")
    print(f"  Accuracy Kendall's tau: [{acc_ci[0]:.4f}, {acc_ci[1]:.4f}], p-value: [{acc_pval_ci[0]:.4f}, {acc_pval_ci[1]:.4f}]")
    print(f"  Runtime Kendall's tau:  [{run_ci[0]:.4f}, {run_ci[1]:.4f}], p-value: [{run_pval_ci[0]:.4f}, {run_pval_ci[1]:.4f}]")
    print(f"  Cost Kendall's tau:     [{cost_ci[0]:.4f}, {cost_ci[1]:.4f}], p-value: [{cost_pval_ci[0]:.4f}, {cost_pval_ci[1]:.4f}]")

    print(
        f"\nBest {model_label} - Kendall's tau: "
        f"accuracy={best_surrogate_model[0]:.4f}, "
        f"runtime={best_surrogate_model[1]:.4f}, "
        f"cost={best_surrogate_model[2]:.4f}"
    )
