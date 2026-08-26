from abc import abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc
from typing import List
import sys

from parameters import LHS_DATA_DIR

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from entity.configuration_set import ConfigurationSet


class Lhs[T: ConfigurationSet]:

    @abstractmethod
    def _dim_order(self) -> list[str]:
        raise NotImplementedError("Dimension order method must be implemented by subclasses.")

    @abstractmethod
    def _generate_configuration(self, snapped, row_idx) -> T:
        return NotImplementedError("Generate configuration method must be implemented by subclasses.")

    @abstractmethod
    def _write_row(self, config: T, feasible: bool) -> dict:
        raise NotImplementedError("Write row method must be implemented by subclasses.")

    @abstractmethod
    def _config_cls(self) -> type[T]:
        raise NotImplementedError("Subclasses must implement _config_cls")

    def _file_name(self) -> str:
        return "lhs_samples.csv"

    def sample(self, n_samples: int, seed: int) -> list[T]:

        bounds = self._config_cls().get_dimensions()
        d = len(self._dim_order())

        sampler = qmc.LatinHypercube(d=d, seed=seed)

        # Map LHS [0, 1) values to discrete model parameter values
        def _snap(col: np.ndarray, values: list) -> np.ndarray:
            indices = np.minimum((col * len(values)).astype(int), len(values) - 1)
            return np.array([values[i] for i in indices], dtype=float)

        raw = sampler.random(n=n_samples)

        snapped = {name: _snap(raw[:, i], bounds[name]).astype(int)
                for i, name in enumerate(self._dim_order())}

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

    def extract_lhs_samples(self, n_samples: int, seed: int):

        configurations = self.sample(n_samples=n_samples, seed=seed)

        # Mock objectives with real_run oracle function
        rows = []
        for config in configurations:
            feasible = config.compute_feasibility()
            rows.append(self._write_row(config, feasible))

        pd.DataFrame(rows).to_csv(LHS_DATA_DIR / self._file_name(), index=False)
        print("Configurations written to ", LHS_DATA_DIR / self._file_name())
