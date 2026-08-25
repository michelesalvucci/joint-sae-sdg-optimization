from pathlib import Path
from typing import List, override

import numpy as np
import pandas as pd
from scipy.stats import qmc

import sys

from cloud_provider.cloud_provider_factory import CloudProviderFactory
from cloud_provider.cloud_provider import CloudProvider
from parameters import LHS_DATA_DIR

sys.path.append(str(Path(__file__).resolve().parent.parent))
from entity.configuration_set import ConfigurationSet


class LhsSampler[T: ConfigurationSet]:

    _cloud_provider: str

    def __init__(self, cloud_provider: str):
        self._cloud_provider = cloud_provider

    def sample(self, n_samples: int, seed: int) -> list[T]:
        cloud_provider: CloudProvider = CloudProviderFactory.get_cloud_provider(self._cloud_provider)

        bounds = {
            'num_inference_steps': ConfigurationSet._num_inference_steps_values,
            'resolution': ConfigurationSet._resolution_values,
            'scheduler': ConfigurationSet._scheduler_values,
            'generator_vcpus': ConfigurationSet._generator_vcpus_values,
            'generator_gpu_type': ConfigurationSet._generator_gpu_type,
            'evaluator_vcpus': ConfigurationSet._evaluator_vcpus_values,
            'evaluator_gpu_type': ConfigurationSet._evaluator_gpu_type,
            'compute_units': ConfigurationSet._compute_values,
            'storage_type': ConfigurationSet._storage_type_values,
            'num_generated_images': ConfigurationSet._num_generated_images_values,
        }

        dim_order = [
            'num_inference_steps', 'resolution', 'scheduler',
            'generator_vcpus', 'generator_gpu_type',
            'evaluator_vcpus', 'evaluator_gpu_type',
            'compute_units', 'storage_type',
            'num_generated_images',
        ]
        d = len(dim_order)

        sampler = qmc.LatinHypercube(d=d, seed=seed)

        # Map LHS [0, 1) values to discrete model parameter values
        def _snap(col: np.ndarray, values: list) -> np.ndarray:
            indices = np.minimum((col * len(values)).astype(int), len(values) - 1)
            return np.array([values[i] for i in indices], dtype=float)

        raw = sampler.random(n=n_samples)

        snapped = {name: _snap(raw[:, i], bounds[name]).astype(int)
                for i, name in enumerate(dim_order)}

        configurations: List[T] = []
        for row_idx in range(n_samples):
            configurations.append(cloud_provider.generate_configuration(snapped, row_idx))

        # Print representation share
        total_combinations = configurations[0].total_combinations()
        configurations_size = len(configurations)
        print(f"Representing {configurations_size/total_combinations*100:.2f}% of total combinations ({total_combinations}).")

        # Print count of feasibles
        feasible_count = sum(config.compute_feasibility() for config in configurations)
        print(f"Generated {n_samples} configurations, of which {feasible_count} are feasible.")

        return configurations


def extract_lhs_samples(provider: str, n_samples: int, seed: int):

    sampler = LhsSampler(cloud_provider=provider)

    configurations = sampler.sample(n_samples=n_samples, seed=seed)

    # Mock objectives with real_run oracle function
    rows = []
    for config in configurations:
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
            "max_requested_vcpus": config.max_requested_vcpus(),
            "accuracy": None,
            "runtime": None,
            "cost": None
        })

    pd.DataFrame(rows).to_csv(LHS_DATA_DIR / "lhs_samples.csv", index=False)
    print("Configurations written to ", LHS_DATA_DIR / "lhs_samples.csv")
