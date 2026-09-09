
import sys
from pathlib import Path
import json
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from sae.generation_manager.generation_manager import Individual
from parameters import CANDIDATES_DATA_DIR, PARETO_FRONT_DIR
from entity.aws_sdg_configuration_set import AwsSdgConfigurationSet
from aws.config_to_iac import config_to_cloudformation
from sae.parameters import CLOUD_PROVIDER_OUTPUT_ABSOLUTE_DIR, CLASSES


def write_candidates_to_csv(candidates: list[Individual], generation: int) -> Path:
    rows = []
    for individual in candidates:
        config = individual.config
        feasible = config.compute_feasibility()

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

    pd.DataFrame(pareto_data).to_csv(PARETO_FRONT_DIR, index=False)
    print("Pareto front saved to ", PARETO_FRONT_DIR)


def generate_templates(measurable_candidates: list[Individual], generator_seed: int, evaluator_seed: int) -> None:
    for candidate in measurable_candidates:
        sample = AwsSdgConfigurationSet(
            num_inference_steps=candidate.config._num_inference_steps,
            resolution=candidate.config._resolution,
            scheduler=candidate.config._scheduler,
            num_generated_images=candidate.config._num_generated_images,
            generator_vcpus=candidate.config._generator_vcpus,
            generator_gpu_type=candidate.config._generator_gpu_type,
            evaluator_vcpus=candidate.config._evaluator_vcpus,
            evaluator_gpu_type=candidate.config._evaluator_gpu_type,
            compute_units=candidate.config._compute_units,
            storage_type=candidate.config._storage_type
        )

        template = config_to_cloudformation(sample, generator_seed=generator_seed, evaluator_seed=evaluator_seed, classes=CLASSES)
        config_encoded = sample.encode()
        output_dir = CLOUD_PROVIDER_OUTPUT_ABSOLUTE_DIR / "aws" / f"pipeline_template_{config_encoded}"
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = output_dir / f"pipeline_template_{config_encoded}.json"
        if not filename.exists():
            with filename.open("w") as f:
                json.dump(template, f, indent=2, default=str)
