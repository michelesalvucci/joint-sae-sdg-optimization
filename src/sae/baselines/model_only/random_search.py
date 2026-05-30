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
    "num_inference_steps": ConfigurationSet._num_inference_steps_values,
    "resolution":          ConfigurationSet._resolution_values,
    "scheduler":           ConfigurationSet._scheduler_values,
    "num_generated_images": ConfigurationSet._num_generated_images_values,
}


def sample(n_samples: int, seed: int) -> List[ConfigurationSetAWS]:
    rng = np.random.default_rng(seed)

    sampled = {
        name: rng.choice(values, size=n_samples)
        for name, values in _MODEL_PARAM_VALUES.items()
    }

    configurations: List[ConfigurationSetAWS] = [
        ConfigurationSetAWS(
            num_inference_steps=int(sampled["num_inference_steps"][i]),
            resolution=int(sampled["resolution"][i]),
            scheduler=int(sampled["scheduler"][i]),
            num_generated_images=int(sampled["num_generated_images"][i]),
            **_FIXED_CLOUD_PARAMS,
        )
        for i in range(n_samples)
    ]

    model_combinations = (
        len(_MODEL_PARAM_VALUES["num_inference_steps"])
        * len(_MODEL_PARAM_VALUES["resolution"])
        * len(_MODEL_PARAM_VALUES["scheduler"])
        * len(_MODEL_PARAM_VALUES["num_generated_images"])
    )
    print(f"Representing {n_samples / model_combinations * 100:.2f}% of model-only combinations ({model_combinations}).")

    feasible_count = sum(c.compute_feasibility() for c in configurations)
    print(f"Generated {n_samples} configurations, of which {feasible_count} are feasible.")

    return configurations


def extract_random_samples(n_samples: int, seed: int):
    configurations = sample(n_samples=n_samples, seed=seed)

    rows = []
    for config in configurations:
        feasible = config.compute_feasibility()
        rows.append({
            "num_inference_steps":  config.get_num_inference_steps(),
            "resolution":           config.get_resolution(),
            "scheduler":            config._scheduler,
            "scheduler_value":      config.get_scheduler(),
            "num_generated_images": config.get_num_generated_images(),
            "generator_vcpus":      config._generator_vcpus,
            "generator_gpu_type":   config._generator_gpu_type,
            "generator_instance_type": config.get_generator_instance_type(),
            "evaluator_vcpus":      config._evaluator_vcpus,
            "evaluator_gpu_type":   config._evaluator_gpu_type,
            "evaluator_instance_type": config.get_evaluator_instance_type(),
            "compute_units":        config.get_compute_units(),
            "storage_type":         config._storage_type,
            "storage_type_value":   config.get_storage_type(),
            "feasible":             feasible,
            "violation_score":      config.constraint_violations_score(),
            "max_requested_vcpus":  config.max_requested_vcpus(),
            "accuracy":             None,
            "runtime":              None,
            "cost":                 None,
        })

    out_path = Path(__file__).resolve().parent.parent.parent.parent.parent / "data" / "model_onnly_random_search_samples.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Configurations written to {out_path}")


if __name__ == "__main__":
    extract_random_samples(n_samples=95, seed=58043)
