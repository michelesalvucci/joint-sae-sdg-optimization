import pandas as pd
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from entity.configuration_set import ConfigurationSet
from sae.generation_manager import Individual


class CloudProvider[T: ConfigurationSet]:

    def resume_configuration_set(self, row: pd.Series) -> T:
        raise NotImplementedError("Resume configuration set method must be implemented by subclasses.")

    def generate_templates(self, measurable_candidates: list[Individual]):
        raise NotImplementedError("Generate templates method must be implemented by subclasses.")

    def generate_configuration(self, snapped, row_idx) -> T:
        raise NotImplementedError("Generate configuration method must be implemented by subclasses.")
