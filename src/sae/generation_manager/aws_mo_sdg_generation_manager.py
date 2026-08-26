import sys
from pathlib import Path
from typing import override

sys.path.append(str(Path(__file__).resolve().parent.parent))

from sae.generation_manager.generation_manager import GenerationManager
from entity.aws_mo_sdg_configuration_set import AwsMoSdgConfigurationSet
from sae.parameters import PRACTITIONER_DEFAULTS_CLOUD


class AwsMoSdgGenerationManager(GenerationManager[AwsMoSdgConfigurationSet]):

    @override
    def _config_cls(self) -> type[AwsMoSdgConfigurationSet]:
        return AwsMoSdgConfigurationSet
    
    @override
    def _encode_chromosome(self, cfg: AwsMoSdgConfigurationSet) -> list[int]:
        steps_vals = AwsMoSdgConfigurationSet.get_dimensions()["num_inference_steps"]
        res_vals   = AwsMoSdgConfigurationSet.get_dimensions()["resolution"]

        def nearest_idx(val: float, vals: list) -> int:
            return min(range(len(vals)), key=lambda i: abs(vals[i] - val))

        sched_raw = cfg._scheduler
        if isinstance(sched_raw, str):
            sched_idx = AwsMoSdgConfigurationSet._SCHED_STR_TO_IDX.get(sched_raw, 0)
        else:
            sched_idx = int(sched_raw) if sched_raw is not None else 0

        return [
            nearest_idx(cfg.get_num_inference_steps(), steps_vals),
            nearest_idx(cfg.get_resolution(),           res_vals),
            sched_idx,
            nearest_idx(cfg.get_num_generated_images(), AwsMoSdgConfigurationSet.get_dimensions()["num_generated_images"])
        ]

    @override
    def _decode_chromosome(self, genes: list[int]) -> AwsMoSdgConfigurationSet:
        _MO_DEFAULTS = PRACTITIONER_DEFAULTS_CLOUD["AWS"]

        """Reconstruct a ConfigurationSet from a list of 9 gene indices."""
        return AwsMoSdgConfigurationSet(
            num_inference_steps=AwsMoSdgConfigurationSet.get_dimensions()["num_inference_steps"][genes[0]],
            resolution=AwsMoSdgConfigurationSet.get_dimensions()["resolution"][genes[1]],
            scheduler=genes[2],
            num_generated_images=AwsMoSdgConfigurationSet.get_dimensions()["num_generated_images"][genes[3]],

            # Practitioner baseline values
            generator_vcpus=_MO_DEFAULTS["generator_vcpus"],
            generator_gpu_type=_MO_DEFAULTS["generator_gpu_type"],
            evaluator_vcpus=_MO_DEFAULTS["evaluator_vcpus"],
            evaluator_gpu_type=_MO_DEFAULTS["evaluator_gpu_type"],
            compute_units=_MO_DEFAULTS["compute_units"],
            storage_type=_MO_DEFAULTS["storage_type"]
        )
