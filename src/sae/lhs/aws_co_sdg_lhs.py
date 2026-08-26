from pathlib import Path
from typing import override

import sys

from .lhs import Lhs

sys.path.append(str(Path(__file__).resolve().parent.parent))
from entity.aws_co_sdg_configuration_set import AwsCoSdgConfigurationSet
from sae.parameters import PRACTITIONER_DEFAULTS_MODEL


class AwsCoSdgLhs(Lhs[AwsCoSdgConfigurationSet]):

    @override
    def _config_cls(self) -> type[AwsCoSdgConfigurationSet]:
        return AwsCoSdgConfigurationSet

    @override
    def _dim_order(self) -> list[str]:
        return [
            'generator_vcpus', 'generator_gpu_type',
            'evaluator_vcpus', 'evaluator_gpu_type',
            'compute_units', 'storage_type',
        ]

    @override
    def _generate_configuration(self, snapped, row_idx) -> AwsCoSdgConfigurationSet:
        return AwsCoSdgConfigurationSet(
            generator_vcpus=int(snapped['generator_vcpus'][row_idx]),
            generator_gpu_type=int(snapped['generator_gpu_type'][row_idx]),
            evaluator_vcpus=int(snapped['evaluator_vcpus'][row_idx]),
            evaluator_gpu_type=int(snapped['evaluator_gpu_type'][row_idx]),
            compute_units=int(snapped['compute_units'][row_idx]),
            storage_type=int(snapped['storage_type'][row_idx]),
            # Practitioner baseline model values
            num_inference_steps=PRACTITIONER_DEFAULTS_MODEL["num_inference_steps"],
            resolution=PRACTITIONER_DEFAULTS_MODEL["resolution"],
            scheduler=PRACTITIONER_DEFAULTS_MODEL["scheduler"],
            num_generated_images=PRACTITIONER_DEFAULTS_MODEL["num_generated_images"],
        )

    def _write_row(self, config: AwsCoSdgConfigurationSet, feasible: bool) -> dict:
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
