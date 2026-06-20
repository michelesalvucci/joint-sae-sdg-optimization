from pathlib import Path
from typing import List, override

import numpy as np
from scipy.stats import qmc
import pandas as pd
import sys


sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from entity.configuration_set import ConfigurationSet
from entity.configuration_set_aws import ConfigurationSetAWS
from .constants import PRACTITIONER_DEFAULTS

# Use AWS defaults for Model-Only baseline
_MO_DEFAULTS = PRACTITIONER_DEFAULTS["AWS"]

sys.path.append(str(Path(__file__).resolve().parent.parent))
from mock_oracle.real_run import real_run_median


class ModelOnlyLhsSampler[T: ConfigurationSet]:

    def sample(self, n_samples: int, seed: int) -> list[T]:
        bounds = {
            'num_inference_steps': ConfigurationSet._num_inference_steps_values,
            'resolution': ConfigurationSet._resolution_values,
            'scheduler': ConfigurationSet._scheduler_values,
            'num_generated_images': ConfigurationSet._num_generated_images_values,
        }

        dim_order = [
            'num_inference_steps', 'resolution', 'scheduler', 'num_generated_images',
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
            configurations.append(self._generate_configuration(snapped, row_idx))

        # Print count of feasibles
        feasible_count = sum(config.compute_feasibility() for config in configurations)
        print(f"Generated {n_samples} configurations, of which {feasible_count} are feasible.")

        return configurations
    
    def _generate_configuration(self, snapped, row_idx) -> T:
        raise NotImplementedError("This method should be implemented in a subclass to convert a snapped row to a ConfigurationSet instance.")
    

class ModelOnlyLhsSamplerAws(ModelOnlyLhsSampler[ConfigurationSetAWS]):

    @override
    def _generate_configuration(self, snapped, row_idx) -> ConfigurationSetAWS:
        return ConfigurationSetAWS(
                num_inference_steps=int(snapped['num_inference_steps'][row_idx]),
                resolution=int(snapped['resolution'][row_idx]),
                scheduler=int(snapped['scheduler'][row_idx]),
                num_generated_images=int(snapped['num_generated_images'][row_idx]),
                # Practitioner baseline cloud values
                generator_vcpus=_MO_DEFAULTS["generator_vcpus"],
                generator_gpu_type=_MO_DEFAULTS["generator_gpu_type"],
                evaluator_vcpus=_MO_DEFAULTS["evaluator_vcpus"],
                evaluator_gpu_type=_MO_DEFAULTS["evaluator_gpu_type"],
                compute_units=_MO_DEFAULTS["compute_units"],
                storage_type=_MO_DEFAULTS["storage_type"],
            )
    

class ModelOnlyLhsSamplerAzure(ModelOnlyLhsSampler[ConfigurationSetAWS]):
    
    @override
    def _generate_configuration(self, snapped, row_idx) -> ConfigurationSetAWS:
        raise NotImplementedError("Azure configuration generation not implemented yet. AWS configuration is being used as a placeholder.")


def extract_lhs_samples(provider: str, n_samples: int, seed: int):
    """
        Provider can be "AWS", "AZURE"
    """

    sampler = ModelOnlyLhsSamplerAws()
    if provider == "AZURE":
        sampler = ModelOnlyLhsSamplerAzure()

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
    pd.DataFrame(rows).to_csv(LHS_DATA_DIR / "lhs_samples_mo.csv", index=False)
    print("Configurations written to data/lhs_samples_mo.csv")
