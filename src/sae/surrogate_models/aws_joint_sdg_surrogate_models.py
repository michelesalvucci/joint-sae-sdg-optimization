from pathlib import Path
from typing import override
from .surrogate_models import SurrogateModel

import sys
sys.path.append(str(Path(__file__).resolve().parent))
from entity.aws_sdg_configuration_set import AwsSdgConfigurationSet


class AwsJointSdgSurrogateModel(SurrogateModel[AwsSdgConfigurationSet]):

    @override
    def _config_to_features(self, cfg: AwsSdgConfigurationSet) -> list[float]:
        cfg_cls = type(cfg)

        # One-hot-encoding of not-ordered categorical variables
        sched_oh = [0.0, 0.0, 0.0, 0.0]
        sched_oh[cfg_cls._SCHED_STR_TO_IDX[cfg.get_scheduler()]] = 1.0

        # Integer encoding of ordered categorical variables
        num_inference_steps_idx = cfg_cls.get_dimensions()["num_inference_steps"].index(cfg.get_num_inference_steps())
        resolution_idx = cfg_cls.get_dimensions()["resolution"].index(cfg.get_resolution())
        num_generated_images_idx = cfg_cls.get_dimensions()["num_generated_images"].index(cfg.get_num_generated_images())

        gen_vcpus_idx = cfg_cls.get_dimensions()["generator_vcpus"].index(cfg._generator_vcpus)
        gen_gpu_oh = [0.0] * len(cfg_cls.get_dimensions()["generator_gpu_type"])
        gen_gpu_oh[cfg._generator_gpu_type] = 1.0

        eval_vcpus_idx = cfg_cls.get_dimensions()["evaluator_vcpus"].index(cfg._evaluator_vcpus)
        eval_gpu_oh = [0.0] * len(cfg_cls.get_dimensions()["evaluator_gpu_type"])
        eval_gpu_oh[cfg._evaluator_gpu_type] = 1.0

        compute_units_idx = cfg_cls.get_dimensions()["compute_units"].index(cfg.get_compute_units())

        storage_oh = [0.0, 0.0, 0.0, 0.0]
        storage_oh[cfg_cls._STORAGE_TYPE_STR_TO_IDX[cfg.get_storage_type()]] = 1.0

        return [
            float(num_inference_steps_idx),
            float(resolution_idx),
            *sched_oh,
            float(gen_vcpus_idx),
            *gen_gpu_oh,
            float(eval_vcpus_idx),
            *eval_gpu_oh,
            float(compute_units_idx),
            *storage_oh,
            float(num_generated_images_idx),
        ]
