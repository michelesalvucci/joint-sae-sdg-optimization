from pathlib import Path
from typing import override

import sys

from .lhs import Lhs

sys.path.append(str(Path(__file__).resolve().parent.parent))
from entity.aws_mo_sdg_configuration_set import AwsMoSdgConfigurationSet
from sae.parameters import PRACTITIONER_DEFAULTS_CLOUD


class AwsMoSdgLhs(Lhs[AwsMoSdgConfigurationSet]):

    @override
    def _config_cls(self) -> type[AwsMoSdgConfigurationSet]:
        return AwsMoSdgConfigurationSet

    @override
    def _dim_order(self) -> list[str]:
        return [
            'num_inference_steps', 'resolution', 'scheduler', 'num_generated_images',
        ]

    @override
    def _generate_configuration(self, snapped, row_idx) -> AwsMoSdgConfigurationSet:
        _MO_DEFAULTS = PRACTITIONER_DEFAULTS_CLOUD["AWS"]
        
        return AwsMoSdgConfigurationSet(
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
    

    def _write_row(self, config: AwsMoSdgConfigurationSet, feasible: bool) -> dict:
        return {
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
        }
