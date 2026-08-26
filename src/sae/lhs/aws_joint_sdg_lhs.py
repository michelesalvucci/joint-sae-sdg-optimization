from pathlib import Path
from typing import override

import sys

from .lhs import Lhs

sys.path.append(str(Path(__file__).resolve().parent.parent))
from entity.aws_sdg_configuration_set import AwsSdgConfigurationSet


class AwsJointSdgLhs(Lhs[AwsSdgConfigurationSet]):

    @override
    def _config_cls(self) -> type[AwsSdgConfigurationSet]:
        return AwsSdgConfigurationSet

    @override
    def _dim_order(self) -> list[str]:
        return [
            'num_inference_steps', 'resolution', 'scheduler',
            'generator_vcpus', 'generator_gpu_type',
            'evaluator_vcpus', 'evaluator_gpu_type',
            'compute_units', 'storage_type',
            'num_generated_images',
        ]

    @override
    def _generate_configuration(self, snapped, row_idx) -> AwsSdgConfigurationSet:
        return AwsSdgConfigurationSet(
            num_inference_steps=int(snapped['num_inference_steps'][row_idx]),
            resolution=int(snapped['resolution'][row_idx]),
            scheduler=int(snapped['scheduler'][row_idx]),
            generator_vcpus=int(snapped['generator_vcpus'][row_idx]),
            generator_gpu_type=int(snapped['generator_gpu_type'][row_idx]),
            evaluator_vcpus=int(snapped['evaluator_vcpus'][row_idx]),
            evaluator_gpu_type=int(snapped['evaluator_gpu_type'][row_idx]),
            compute_units=int(snapped['compute_units'][row_idx]),
            num_generated_images=int(snapped['num_generated_images'][row_idx]),
            storage_type=int(snapped['storage_type'][row_idx]),
        )

    def _write_row(self, config: AwsSdgConfigurationSet, feasible: bool) -> dict:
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
