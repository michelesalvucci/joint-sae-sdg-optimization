from itertools import product
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

import sys

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))
from entity.configuration_set import ConfigurationSet
from entity.configuration_set_aws import ConfigurationSetAWS


# Fixed cloud parameters (defaults from ConfigurationSetAWS)
_FIXED_CLOUD_PARAMS = {
    "generator_vcpus":    16,
    "generator_gpu_type": 3,
    "evaluator_vcpus":    32,
    "evaluator_gpu_type": 1,
    "compute_units":      2,
    "storage_type":       0,
}

# Model-only parameter space
_MODEL_PARAM_VALUES = {
    "num_inference_steps":  ConfigurationSet._num_inference_steps_values,
    "resolution":           ConfigurationSet._resolution_values,
    "scheduler":            ConfigurationSet._scheduler_values,
    "num_generated_images": ConfigurationSet._num_generated_images_values,
}


def sample(n_samples: int = None, seed: int = None) -> List[ConfigurationSetAWS]:
    values = list(_MODEL_PARAM_VALUES.values())

    all_configurations: List[ConfigurationSetAWS] = [
        ConfigurationSetAWS(
            num_inference_steps=combo[0],
            resolution=combo[1],
            scheduler=combo[2],
            num_generated_images=combo[3],
            **_FIXED_CLOUD_PARAMS,
        )
        for combo in product(*values)
    ]

    total = len(all_configurations)
    if n_samples is not None and n_samples < total:
        rng = np.random.default_rng(seed)
        indices = rng.choice(total, size=n_samples, replace=False)
        indices.sort()
        configurations = [all_configurations[i] for i in indices]
    else:
        configurations = all_configurations

    print(f"Representing {len(configurations) / total * 100:.2f}% of model-only combinations ({total}).")

    feasible_count = sum(c.compute_feasibility() for c in configurations)
    print(f"Generated {len(configurations)} configurations, of which {feasible_count} are feasible.")

    return configurations


def extract_grid_samples(n_samples: int = None, seed: int = None):
    configurations = sample(n_samples=n_samples, seed=seed)

    rows = []
    for config in configurations:
        feasible = config.compute_feasibility()
        rows.append({
            "num_inference_steps":     config.get_num_inference_steps(),
            "resolution":              config.get_resolution(),
            "scheduler":               config._scheduler,
            "scheduler_value":         config.get_scheduler(),
            "num_generated_images":    config.get_num_generated_images(),
            "generator_vcpus":         config._generator_vcpus,
            "generator_gpu_type":      config._generator_gpu_type,
            "generator_instance_type": config.get_generator_instance_type(),
            "evaluator_vcpus":         config._evaluator_vcpus,
            "evaluator_gpu_type":      config._evaluator_gpu_type,
            "evaluator_instance_type": config.get_evaluator_instance_type(),
            "compute_units":           config.get_compute_units(),
            "storage_type":            config._storage_type,
            "storage_type_value":      config.get_storage_type(),
            "feasible":                feasible,
            "violation_score":         config.constraint_violations_score(),
            "max_requested_vcpus":     config.max_requested_vcpus(),
            "accuracy":                None,
            "runtime":                 None,
            "cost":                    None,
        })

    out_path = Path(__file__).resolve().parent.parent.parent.parent.parent / "data" / "model_only_grid_search_samples.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Configurations written to {out_path}")


if __name__ == "__main__":
    extract_grid_samples(n_samples=95, seed=62823)
