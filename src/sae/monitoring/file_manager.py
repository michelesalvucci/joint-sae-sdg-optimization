
import sys
from pathlib import Path

import pandas as pd
sys.path.append(str(Path(__file__).resolve().parent))
from generation_manager import Individual
sys.path.append(str(Path(__file__).resolve().parent.parent))
from mock_oracle.real_run import real_run_median

def write_candidates_to_csv(candidates: list[Individual], generation: int) -> Path:
    rows = []
    for individual in candidates:
        config = individual.config
        feasible = config.compute_feasibility()
        # Oracle prediction, Only for simulation (can leave it), actual implementation should perform real run and write actual values
        if feasible:
            accuracy, runtime, cost, _, _, _, accuracy_std = real_run_median(individual.config, fe_start=0)
        else:
            accuracy, runtime, cost, accuracy_std = None, None, None, None

        rows.append({
            "num_inference_steps": config.get_num_inference_steps(),
            "resolution": config.get_resolution(),
            "scheduler": config._scheduler,
            "scheduler_value": config.get_scheduler(),
            "num_generated_images": config.get_num_generated_images(),
            "generator_instance_type": config.generator_instance_type,
            "generator_instance_type_value": config.get_generator_instance_type(),
            "evaluator_instance_type": config.evaluator_instance_type,
            "evaluator_instance_type_value": config.get_evaluator_instance_type(),
            "pricing_strategy": config._pricing_strategy,
            "pricing_strategy_value": config.get_pricing_strategy(),
            "compute_units": config.get_compute_units(),
            "storage_type": config._storage_type,
            "storage_type_value": config.get_storage_type(),
            "feasible": feasible,
            "violation_score": config.constraint_violations_score(),
            "pred_accuracy": individual.accuracy,
            "pred_runtime": individual.runtime,
            "pred_cost": individual.cost,
            "accuracy": accuracy,
            "runtime": runtime,
            "cost": cost,
            "accuracy_std": accuracy_std,
        })

    CANDIDATES_DATA_DIR = Path(__file__).resolve().parent.parent.parent.parent / "logs" / "candidates"
    CANDIDATES_DATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(CANDIDATES_DATA_DIR / f"candidates_evaluated_{int(generation)}.csv", index=False)
    print(f"Candidates for generation {generation} saved to ", CANDIDATES_DATA_DIR / f"candidates_evaluated_{int(generation)}.csv")
    return CANDIDATES_DATA_DIR / f"candidates_evaluated_{int(generation)}.csv"


def write_pareto_front_to_csv(pareto_front: list[Individual]) -> Path:
    pareto_data = []
    for ind in pareto_front:
        pareto_data.append({
            "num_inference_steps": ind.config.get_num_inference_steps(),
            "resolution": ind.config.get_resolution(),
            "scheduler": ind.config.get_scheduler(),
            "num_generated_images": ind.config.get_num_generated_images(),
            "generator_instance_type": ind.config.get_generator_instance_type(),
            "evaluator_instance_type": ind.config.get_evaluator_instance_type(),
            "pricing_strategy": ind.config.get_pricing_strategy(),
            "compute_units": ind.config.get_compute_units(),
            "storage_type": ind.config.get_storage_type(),
            "accuracy": ind.accuracy,
            "runtime": ind.runtime,
            "cost": ind.cost
        })
    LOG_DIR = Path(__file__).resolve().parent.parent.parent.parent / "logs" / "final_results"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pareto_data).to_csv(LOG_DIR / "final_pareto_front.csv", index=False)
    print("Final Pareto front saved to ", LOG_DIR / "final_pareto_front.csv")