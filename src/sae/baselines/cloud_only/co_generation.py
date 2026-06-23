from typing import override
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from generation_manager import GenerationManager
from entity.configuration_set import ConfigurationSet
from entity.configuration_set_aws import ConfigurationSetAWS
PRACTITIONER_DEFAULTS = {
    "num_inference_steps": 25,
    "resolution": 512,
    "scheduler": 0,
    "num_generated_images": 100,
}


class CloudOnlyGeneration(GenerationManager):

    @override
    @property
    def GENE_RANGES(self) -> list[int]:
        """Cloud-only parameters only (6 genes)."""
        return [
            len(ConfigurationSet._generator_vcpus_values),
            len(ConfigurationSet._generator_gpu_type),
            len(ConfigurationSet._evaluator_vcpus_values),
            len(ConfigurationSet._evaluator_gpu_type),
            len(ConfigurationSet._compute_values),
            len(ConfigurationSetAWS._storage_type_values)
        ]

    @override
    def _encode_chromosome(self, cfg: ConfigurationSetAWS) -> list[int]:
        """Encode cloud parameters only."""
        compute_vals = ConfigurationSet._compute_values

        def nearest_idx(val: float, vals: list) -> int:
            return min(range(len(vals)), key=lambda i: abs(vals[i] - val))

        return [
            nearest_idx(cfg._generator_vcpus, ConfigurationSet._generator_vcpus_values),
            int(cfg._generator_gpu_type) % len(ConfigurationSet._generator_gpu_type),
            nearest_idx(cfg._evaluator_vcpus, ConfigurationSet._evaluator_vcpus_values),
            int(cfg._evaluator_gpu_type) % len(ConfigurationSet._evaluator_gpu_type),
            nearest_idx(cfg.get_compute_units(), compute_vals),
            int(cfg._storage_type) % len(ConfigurationSetAWS._storage_type_values),
        ]

    @override
    def _decode_chromosome(self, genes: list[int]) -> ConfigurationSetAWS:
        """Reconstruct a ConfigurationSet from a list of 6 cloud-only gene indices."""
        return ConfigurationSetAWS(
            # Model-only baseline values (fixed)
            num_inference_steps=PRACTITIONER_DEFAULTS["num_inference_steps"],
            resolution=PRACTITIONER_DEFAULTS["resolution"],
            scheduler=PRACTITIONER_DEFAULTS["scheduler"],
            num_generated_images=PRACTITIONER_DEFAULTS["num_generated_images"],

            # Cloud parameters (variable)
            generator_vcpus=ConfigurationSet._generator_vcpus_values[genes[0]],
            generator_gpu_type=genes[1],
            evaluator_vcpus=ConfigurationSet._evaluator_vcpus_values[genes[2]],
            evaluator_gpu_type=genes[3],
            compute_units=ConfigurationSet._compute_values[genes[4]],
            storage_type=genes[5]
        )
