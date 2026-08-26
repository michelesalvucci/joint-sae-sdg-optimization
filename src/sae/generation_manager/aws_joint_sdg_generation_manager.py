import sys
from pathlib import Path
from typing import override

sys.path.append(str(Path(__file__).resolve().parent.parent))

from sae.generation_manager.generation_manager import GenerationManager
from entity.aws_sdg_configuration_set import AwsSdgConfigurationSet

class AwsJointSdgGenerationManager(GenerationManager[AwsSdgConfigurationSet]):

    @override
    def _config_cls(self) -> type[AwsSdgConfigurationSet]:
        return AwsSdgConfigurationSet

    @override
    def _encode_chromosome(self, cfg: AwsSdgConfigurationSet) -> list[int]:
        """
        Map a ConfigurationSet to a list of gene indices.
        Genes 5-9: cloud parameters.
        Each gene is the index of the parameter value within its allowed list.
        Non-grid values are snapped to the nearest allowed value.
        """
        steps_vals = cfg.get_dimensions()["num_inference_steps"]
        res_vals   = cfg.get_dimensions()["resolution"]
        compute_vals = cfg.get_dimensions()["compute_units"]

        def nearest_idx(val: float, vals: list) -> int:
            return min(range(len(vals)), key=lambda i: abs(vals[i] - val))

        sched_raw = cfg._scheduler
        if isinstance(sched_raw, str):
            sched_idx = AwsSdgConfigurationSet._SCHED_STR_TO_IDX.get(sched_raw, 0)
        else:
            sched_idx = int(sched_raw) if sched_raw is not None else 0

        return [
            # Diffusion hyperparameters
            nearest_idx(cfg.get_num_inference_steps(), steps_vals),
            nearest_idx(cfg.get_resolution(),           res_vals),
            sched_idx,
            # N synthetic images
            nearest_idx(cfg.get_num_generated_images(), cfg.get_dimensions()["num_generated_images"]),
            # Cloud parameters
            nearest_idx(cfg._generator_vcpus, cfg.get_dimensions()["generator_vcpus"]),
            int(cfg._generator_gpu_type) % len(cfg.get_dimensions()["generator_gpu_type"]),
            nearest_idx(cfg._evaluator_vcpus, cfg.get_dimensions()["evaluator_vcpus"]),
            int(cfg._evaluator_gpu_type) % len(cfg.get_dimensions()["evaluator_gpu_type"]),
            nearest_idx(cfg.get_compute_units(), compute_vals),
            int(cfg._storage_type)        % len(cfg.get_dimensions()["storage_type"]),
        ]

    @override
    def _decode_chromosome(self, genes: list[int]) -> AwsSdgConfigurationSet:
        return AwsSdgConfigurationSet(
            num_inference_steps=AwsSdgConfigurationSet.get_dimensions()["num_inference_steps"][genes[0]],
            resolution=AwsSdgConfigurationSet.get_dimensions()["resolution"][genes[1]],
            scheduler=genes[2],
            num_generated_images=AwsSdgConfigurationSet.get_dimensions()["num_generated_images"][genes[3]],
            # Cloud parameters
            generator_vcpus=AwsSdgConfigurationSet.get_dimensions()["generator_vcpus"][genes[4]],
            generator_gpu_type=genes[5],
            evaluator_vcpus=AwsSdgConfigurationSet.get_dimensions()["evaluator_vcpus"][genes[6]],
            evaluator_gpu_type=genes[7],
            compute_units=AwsSdgConfigurationSet.get_dimensions()["compute_units"][genes[8]],
            storage_type=genes[9],
        )
