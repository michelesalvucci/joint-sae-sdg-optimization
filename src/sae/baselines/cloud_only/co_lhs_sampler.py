from pathlib import Path
from typing import List, override

import numpy as np
from scipy.stats import qmc
import pandas as pd
import sys


sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))
from entity.configuration_set import ConfigurationSet
from entity.configuration_set_aws import ConfigurationSetAWS

sys.path.append(str(Path(__file__).resolve().parent))
from parameters import PRACTITIONER_DEFAULTS_MODEL


class CloudOnlyLhsSampler[T: ConfigurationSet]:

    def sample(self, n_samples: int, seed: int) -> list[T]:
        bounds = {
            'generator_vcpus': ConfigurationSet._generator_vcpus_values,
            'generator_gpu_type': ConfigurationSet._generator_gpu_type,
            'evaluator_vcpus': ConfigurationSet._evaluator_vcpus_values,
            'evaluator_gpu_type': ConfigurationSet._evaluator_gpu_type,
            'compute_units': ConfigurationSet._compute_values,
            'storage_type': ConfigurationSet._storage_type_values,
        }

        dim_order = [
            'generator_vcpus', 'generator_gpu_type',
            'evaluator_vcpus', 'evaluator_gpu_type',
            'compute_units', 'storage_type',
        ]
        d = len(dim_order)

        sampler = qmc.LatinHypercube(d=d, seed=seed)

        # Map LHS [0, 1) values to discrete cloud parameter values
        def _snap(col: np.ndarray, values: list) -> np.ndarray:
            indices = np.minimum((col * len(values)).astype(int), len(values) - 1)
            return np.array([values[i] for i in indices], dtype=float)

        raw = sampler.random(n=n_samples)

        snapped = {name: _snap(raw[:, i], bounds[name]).astype(int)
                for i, name in enumerate(dim_order)}

        configurations: List[T] = []
        for row_idx in range(n_samples):
            configurations.append(self._generate_configuration(snapped, row_idx))

        # Print count of feasibles
        feasible_count = sum(config.compute_feasibility() for config in configurations)
        print(f"Generated {n_samples} configurations, of which {feasible_count} are feasible.")

        return configurations

    def _generate_configuration(self, snapped, row_idx) -> T:
        raise NotImplementedError("This method should be implemented in a subclass to convert a snapped row to a ConfigurationSet instance.")


class CloudOnlyLhsSamplerAws(CloudOnlyLhsSampler[ConfigurationSetAWS]):

    @override
    def _generate_configuration(self, snapped, row_idx) -> ConfigurationSetAWS:
        return ConfigurationSetAWS(
                generator_vcpus=int(snapped['generator_vcpus'][row_idx]),
                generator_gpu_type=int(snapped['generator_gpu_type'][row_idx]),
                evaluator_vcpus=int(snapped['evaluator_vcpus'][row_idx]),
                evaluator_gpu_type=int(snapped['evaluator_gpu_type'][row_idx]),
                compute_units=int(snapped['compute_units'][row_idx]),
                storage_type=int(snapped['storage_type'][row_idx]),
                # Practitioner baseline model values
                num_inference_steps=PRACTITIONER_DEFAULTS_MODEL["num_inference_steps"],
                resolution=PRACTITIONER_DEFAULTS_MODEL["resolution"],
                scheduler=PRACTITIONER_DEFAULTS_MODEL["scheduler"],
                num_generated_images=PRACTITIONER_DEFAULTS_MODEL["num_generated_images"],
            )


class CloudOnlyLhsSamplerAzure(CloudOnlyLhsSampler[ConfigurationSetAWS]):

    @override
    def _generate_configuration(self, snapped, row_idx) -> ConfigurationSetAWS:
        raise NotImplementedError("Azure configuration generation not implemented yet. AWS configuration is being used as a placeholder.")


def extract_lhs_samples(provider: str, n_samples: int, seed: int):
    """
        Provider can be "AWS", "AZURE"
    """

    sampler = CloudOnlyLhsSamplerAws()
    if provider == "AZURE":
        sampler = CloudOnlyLhsSamplerAzure()

    configurations = sampler.sample(n_samples=n_samples, seed=seed)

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

    LHS_DATA_DIR = Path(__file__).resolve().parent.parent.parent.parent.parent / "data"
    pd.DataFrame(rows).to_csv(LHS_DATA_DIR / "lhs_samples_bo.csv", index=False)
    print("Configurations written to data/lhs_samples_bo.csv")
