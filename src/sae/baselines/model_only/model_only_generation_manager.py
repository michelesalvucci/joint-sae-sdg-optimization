from typing import override
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from generation_manager import GenerationManager
from entity.configuration_set import ConfigurationSet
from entity.configuration_set_aws import ConfigurationSetAWS


class ModelOnlyGenerationManager(GenerationManager):

    @override
    @property
    def GENE_RANGES(self) -> list[int]:
        return [
            len(ConfigurationSet._num_inference_steps_values),
            len(ConfigurationSet._resolution_values),
            len(ConfigurationSet._scheduler_values),
            len(ConfigurationSet._num_generated_images_values)
        ]

    @override
    def _encode_chromosome(self, cfg: ConfigurationSetAWS) -> list[int]:
        steps_vals = ConfigurationSet._num_inference_steps_values
        res_vals   = ConfigurationSet._resolution_values

        def nearest_idx(val: float, vals: list) -> int:
            return min(range(len(vals)), key=lambda i: abs(vals[i] - val))

        sched_raw = cfg._scheduler
        if isinstance(sched_raw, str):
            sched_idx = ConfigurationSet._SCHED_STR_TO_IDX.get(sched_raw, 0)
        else:
            sched_idx = int(sched_raw) if sched_raw is not None else 0

        return [
            nearest_idx(cfg.get_num_inference_steps(), steps_vals),
            nearest_idx(cfg.get_resolution(),           res_vals),
            sched_idx,
            nearest_idx(cfg.get_num_generated_images(), ConfigurationSet._num_generated_images_values)
        ]

    @override
    def _decode_chromosome(self, genes: list[int]) -> ConfigurationSetAWS:
        """Reconstruct a ConfigurationSet from a list of 9 gene indices."""
        return ConfigurationSetAWS(
            num_inference_steps=ConfigurationSet._num_inference_steps_values[genes[0]],
            resolution=ConfigurationSet._resolution_values[genes[1]],
            scheduler=genes[2],
            num_generated_images=ConfigurationSet._num_generated_images_values[genes[3]],

            # Practictioner baseline values
            generator_instance_type=3,
            evaluator_instance_type=0,
            pricing_strategy=0,
            compute_units=2,
            storage_type=0
        )
