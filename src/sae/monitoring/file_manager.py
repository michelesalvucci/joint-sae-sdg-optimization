
import sys
from pathlib import Path

import pandas as pd
sys.path.append(str(Path(__file__).resolve().parent))
from generation_manager import Individual
sys.path.append(str(Path(__file__).resolve().parent.parent))


def write_candidates_to_csv(candidates: list[Individual], generation: int) -> Path:
    rows = []
    for individual in candidates:
        config = individual.config
        feasible = config.compute_feasibility()
        accuracy, runtime, cost = None, None, None

        rows.append({
            "num_inference_steps": config.get_num_inference_steps(),
            "resolution": config.get_resolution(),
            "scheduler": config._scheduler,
            "scheduler_value": config.get_scheduler(),
            "num_generated_images": config.get_num_generated_images(),
            "generator_vcpus": config._generator_vcpus,
            "generator_gpu_type": config._generator_gpu_type,
            "generator_instance_type": config.get_generator_instance_type(),
            "evaluator_vcpus": config._evaluator_vcpus,
            "evaluator_gpu_type": config._evaluator_gpu_type,
            "evaluator_instance_type": config.get_evaluator_instance_type(),
            "compute_units": config.get_compute_units(),
            "storage_type": config._storage_type,
            "storage_type_value": config.get_storage_type(),
            "feasible": feasible,
            "violation_score": config.constraint_violations_score(),
            "pred_accuracy": individual.accuracy,
            "pred_runtime": individual.runtime,
            "pred_cost": individual.cost,
            "accuracy": individual.accuracy,
            "runtime": individual.runtime,
            "cost": individual.cost
        })

    CANDIDATES_DATA_DIR = Path(__file__).resolve().parent.parent.parent.parent / "logs" / "candidates"
    CANDIDATES_DATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(CANDIDATES_DATA_DIR / f"candidates_evaluated_{int(generation)}.csv", index=False)
    print(f"Candidates for generation {generation} saved to ", CANDIDATES_DATA_DIR / f"candidates_evaluated_{int(generation)}.csv")
    return CANDIDATES_DATA_DIR / f"candidates_evaluated_{int(generation)}.csv"


def write_pareto_front_to_csv(pareto_front: list[Individual], path: Path = None) -> Path:
    pareto_data = []
    for ind in pareto_front:
        pareto_data.append({
            "num_inference_steps": ind.config.get_num_inference_steps(),
            "resolution": ind.config.get_resolution(),
            "scheduler": ind.config.get_scheduler(),
            "num_generated_images": ind.config.get_num_generated_images(),
            "generator_vcpus": ind.config._generator_vcpus,
            "generator_gpu_type": ind.config._generator_gpu_type,
            "evaluator_vcpus": ind.config._evaluator_vcpus,
            "evaluator_gpu_type": ind.config._evaluator_gpu_type,
            "compute_units": ind.config.get_compute_units(),
            "storage_type": ind.config.get_storage_type(),
            "accuracy": ind.accuracy,
            "runtime": ind.runtime,
            "cost": ind.cost
        })

    if path is None:
        LOG_DIR = Path(__file__).resolve().parent.parent.parent.parent / "logs" / "final_results"
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        path = LOG_DIR / "final_pareto_front.csv"

    pd.DataFrame(pareto_data).to_csv(path, index=False)
    print("Final Pareto front saved to ", path)