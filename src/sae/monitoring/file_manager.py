
import sys
from pathlib import Path

import pandas as pd
sys.path.append(str(Path(__file__).resolve().parent))
from generation import Individual
sys.path.append(str(Path(__file__).resolve().parent.parent))
from mock_oracle.real_run import real_run_median

# TODO: to be converted to Pandas
def write_candidates_to_csv(candidates: list[Individual], generation: int) -> Path:
    header = [
        "num_inference_steps",
        "resolution",
        "scheduler",
        "scheduler_value",
        "num_generated_images",
        "generator_instance_type",
        "generator_instance_type_value",
        "evaluator_instance_type",
        "evaluator_instance_type_value",
        "pricing_strategy",
        "pricing_strategy_value",
        "compute_units",
        "storage_type",
        "storage_type_value",
        "feasible",
        "violation_score",
        "pred_accuracy",
        "pred_runtime",
        "pred_cost",
        "accuracy",
        "runtime",
        "cost"
    ]
    with open(f"data/candidates_evaluated_{int(generation)}.csv", "w", encoding="utf-8") as f:
        f.write(",".join(header))

        for individual in candidates:
            # Oracle prediction, Only for simulation (can leave it), actual implementation should perform real run and write actual values
            if individual.config.compute_feasibility():
                accuracy, runtime, cost, _, _, _ = real_run_median(individual.config, fe_start=0)
 
            f.write("\n")
            config = individual.config
            row = [
                str(config.get_num_inference_steps()),
                str(config.get_resolution()),
                str(config._scheduler),
                str(config.get_scheduler()),
                str(config.get_num_generated_images()),
                str(config.generator_instance_type),
                str(config.get_generator_instance_type()),
                str(config.evaluator_instance_type),
                str(config.get_evaluator_instance_type()),
                str(config._pricing_strategy),
                str(config.get_pricing_strategy()),
                str(config.get_compute_units()),
                str(config._storage_type),
                str(config.get_storage_type()),
                str(config.compute_feasibility()),
                str(config.constraint_violations_score()),
                str(individual.accuracy),
                str(individual.runtime),
                str(individual.cost),
                str(accuracy),
                str(runtime),
                str(cost)
            ]
            f.write(",".join(row))

    return Path(f"data/candidates_evaluated_{int(generation)}.csv").resolve()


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
    pareto_df = pd.DataFrame(pareto_data)
    LOG_DIR = Path(__file__).resolve().parent.parent.parent.parent / "logs" / "final_results"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    pareto_df.to_csv(LOG_DIR / "final_pareto_front.csv", index=False)
    print("Final Pareto front saved to ", LOG_DIR / "final_pareto_front.csv")