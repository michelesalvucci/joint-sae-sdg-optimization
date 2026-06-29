
import secrets
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from sae.generation_manager import Individual
from entity.configuration_set_aws import ConfigurationSet, ConfigurationSetAWS
from entity.configuration_set_aws import ConfigurationSetAWS
from entity.configuration_set import KEYS, ConfigurationSet
from sae.surrogate_models import SurrogateModel
from analysis.confidence_intervals import confidence_interval


def _load_latest_surrogate():
    training_data = pd.read_csv(Path(__file__).resolve().parent / "training_data.csv") # LHS of real case + samples

    population: list[Individual] = []
    for _, row in training_data.iterrows():
        config: ConfigurationSet = ConfigurationSetAWS(**{k: v for k, v in row.to_dict().items() if k in KEYS})
        ind = Individual(config=config, accuracy=row['accuracy'], runtime=row['runtime'], cost=row['cost'])
        if config.compute_feasibility():
            population.append(ind)

    accuracy_taus = []
    accuracy_pvals = []
    runtime_taus = []
    runtime_pvals = []
    cost_taus = []
    cost_pvals = []
    best_surrogate_model = None

    for i in range(82):
        rf_seed = secrets.randbits(32)
        split_seed = secrets.randbits(32)
        surrogate_models = SurrogateModel(random_state=rf_seed)

        tau_acc, pval_acc, tau_run, pval_run, tau_cost, pval_cost = surrogate_models.init_design_check_overfitting(
            list(filter(lambda ind: ind.config.compute_feasibility(), population)), 
            test_random_state=split_seed, 
            test_size=0.20)
        print(f"Run {i+1:02d} - RF Seed: {rf_seed} - Split Seed: {split_seed} - Kendall's tau: accuracy={tau_acc:.4f} (p={pval_acc:.4f}), runtime={tau_run:.4f} (p={pval_run:.4f}), cost={tau_cost:.4f} (p={pval_cost:.4f})")
        
        if best_surrogate_model is None or (tau_acc > best_surrogate_model[0] and tau_run > best_surrogate_model[1] and tau_cost > best_surrogate_model[2]):
            best_surrogate_model = (tau_acc, tau_run, tau_cost, surrogate_models)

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

    print(f"\nBest surrogate model - Kendall's tau: accuracy={best_surrogate_model[0]:.4f}, runtime={best_surrogate_model[1]:.4f}, cost={best_surrogate_model[2]:.4f}")



if __name__ == "__main__":
    _load_latest_surrogate()
