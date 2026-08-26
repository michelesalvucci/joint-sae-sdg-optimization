import sys
from pathlib import Path
from typing import override

sys.path.append(str(Path(__file__).resolve().parent.parent))

from sae.generation_manager.generation_manager import GenerationManager
from entity.aws_co_sdg_configuration_set import AwsCoSdgConfigurationSet
from sae.parameters import PRACTITIONER_DEFAULTS_MODEL


class AwsCoSdgGenerationManager(GenerationManager[AwsCoSdgConfigurationSet]):

    @override
    def _config_cls(self) -> type[AwsCoSdgConfigurationSet]:
        return AwsCoSdgConfigurationSet

    @override
    def _encode_chromosome(self, cfg: AwsCoSdgConfigurationSet) -> list[int]:
        """Encode cloud parameters only."""
        compute_vals = cfg.get_dimensions()["compute_units"]

        def nearest_idx(val: float, vals: list) -> int:
            return min(range(len(vals)), key=lambda i: abs(vals[i] - val))

        return [
            nearest_idx(cfg._generator_vcpus, cfg.get_dimensions()["generator_vcpus"]),
            int(cfg._generator_gpu_type) % len(cfg.get_dimensions()["generator_gpu_type"]),
            nearest_idx(cfg._evaluator_vcpus, cfg.get_dimensions()["evaluator_vcpus"]),
            int(cfg._evaluator_gpu_type) % len(cfg.get_dimensions()["evaluator_gpu_type"]),
            nearest_idx(cfg.get_compute_units(), compute_vals),
            int(cfg._storage_type) % len(cfg.get_dimensions()["storage_type"]),
        ]

    @override
    def _decode_chromosome(self, genes: list[int]) -> AwsCoSdgConfigurationSet:
        return AwsCoSdgConfigurationSet(
            # Model-only baseline values (fixed)
            num_inference_steps=PRACTITIONER_DEFAULTS_MODEL["num_inference_steps"],
            resolution=PRACTITIONER_DEFAULTS_MODEL["resolution"],
            scheduler=PRACTITIONER_DEFAULTS_MODEL["scheduler"],
            num_generated_images=PRACTITIONER_DEFAULTS_MODEL["num_generated_images"],

            # Cloud parameters (variable)
            generator_vcpus=AwsCoSdgConfigurationSet.get_dimensions()["generator_vcpus"][genes[0]],
            generator_gpu_type=genes[1],
            evaluator_vcpus=AwsCoSdgConfigurationSet.get_dimensions()["evaluator_vcpus"][genes[2]],
            evaluator_gpu_type=genes[3],
            compute_units=AwsCoSdgConfigurationSet.get_dimensions()["compute_units"][genes[4]],
            storage_type=genes[5],
        )
