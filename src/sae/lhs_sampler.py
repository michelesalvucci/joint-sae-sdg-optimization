from pathlib import Path
from typing import List, override

import numpy as np
import pandas as pd
from scipy.stats import qmc

import sys


sys.path.append(str(Path(__file__).resolve().parent.parent))
from entity.configuration_set import ConfigurationSet
from entity.configuration_set_aws import ConfigurationSetAWS
# from entity.configuration_set_azure import ConfigurationSetAzure

sys.path.append(str(Path(__file__).resolve().parent.parent))
from mock_oracle.real_run import real_run_median


class LhsSampler[T: ConfigurationSet]:

    def sample(self, n_samples: int, seed: int) -> list[T]:
        bounds = {
            'num_inference_steps': ConfigurationSet._num_inference_steps_values,
            'resolution': ConfigurationSet._resolution_values,
            'scheduler': ConfigurationSet._scheduler_values,
            'generator_instance_type': ConfigurationSet._generator_instance_type_values,
            'evaluator_instance_type': ConfigurationSet._evaluator_instance_type_values,
            'pricing_strategy': ConfigurationSet._pricing_strategy_values,
            'compute_units': ConfigurationSet._compute_values,
            'storage_type': ConfigurationSet._storage_type_values,
            'num_generated_images': ConfigurationSet._num_generated_images_values,
        }

        dim_order = [
            'num_inference_steps', 'resolution', 'scheduler',
            'generator_instance_type', 'evaluator_instance_type',
            'pricing_strategy', 'compute_units', 'storage_type',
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
            configurations.append(self._generate_configuration(snapped, row_idx))

        # Print representation share
        total_combinations = configurations[0].total_combinations()
        configurations_size = len(configurations)
        print(f"Representing {configurations_size/total_combinations*100:.2f}% of total combinations ({total_combinations}).")

        # Print count of feasibles
        feasible_count = sum(config.compute_feasibility() for config in configurations)
        print(f"Generated {n_samples} configurations, of which {feasible_count} are feasible.")

        return configurations
    
    def _generate_configuration(self, snapped, row_idx) -> T:
        raise NotImplementedError("This method should be implemented in a subclass to convert a snapped row to a ConfigurationSet instance.")
    

class LhsSamplerAws(LhsSampler[ConfigurationSetAWS]):

    @override
    def _generate_configuration(self, snapped, row_idx) -> ConfigurationSetAWS:
        return ConfigurationSetAWS(
                num_inference_steps=int(snapped['num_inference_steps'][row_idx]),
                resolution=int(snapped['resolution'][row_idx]),
                scheduler=int(snapped['scheduler'][row_idx]),
                generator_instance_type=int(snapped['generator_instance_type'][row_idx]),
                evaluator_instance_type=int(snapped['evaluator_instance_type'][row_idx]),
                pricing_strategy=int(snapped['pricing_strategy'][row_idx]),
                compute_units=int(snapped['compute_units'][row_idx]),
                num_generated_images=int(snapped['num_generated_images'][row_idx]),
                storage_type=int(snapped['storage_type'][row_idx]),
            )
    

class LhsSamplerAzure(LhsSampler[ConfigurationSetAWS]):
    
    @override
    def _generate_configuration(self, snapped, row_idx) -> ConfigurationSetAWS:
        raise NotImplementedError("Azure configuration generation not implemented yet. AWS configuration is being used as a placeholder.")


def extract_lhs_samples(provider: str, n_samples: int, seed: int):
    """
        Provider can be "AWS", "AZURE"
    """

    sampler = LhsSamplerAws()
    if provider == "AZURE":
        sampler = LhsSamplerAzure()

    configurations = sampler.sample(n_samples=n_samples, seed=seed)

    # Mock objectives with real_run oracle function
    rows = []
    for config in configurations:
        feasible = config.compute_feasibility()
        accuracy, runtime, cost, _, _, _, accuracy_std = real_run_median(config, fe_start=0)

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
            "max_requested_vcpus": config.max_requested_vcpus(),
            "accuracy": accuracy if feasible else None,
            "runtime": runtime if feasible else None,
            "cost": cost if feasible else None,
            "accuracy_std": accuracy_std if feasible else None,
        })

    LHS_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
    pd.DataFrame(rows).to_csv(LHS_DATA_DIR / "lhs_samples.csv", index=False)
    print("Configurations written to data/lhs_samples.csv")
