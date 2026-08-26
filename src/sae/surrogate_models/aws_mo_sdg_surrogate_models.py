from pathlib import Path
from typing import override
from .surrogate_models import SurrogateModel

import sys
sys.path.append(str(Path(__file__).resolve().parent))
from entity.aws_mo_sdg_configuration_set import AwsMoSdgConfigurationSet


class AwsMoSdgSurrogateModel(SurrogateModel[AwsMoSdgConfigurationSet]):   

    @override
    def _config_to_features(self, cfg: AwsMoSdgConfigurationSet) -> list[float]:
        cfg_cls = type(cfg)

        # One-hot-encoding of not-ordered categorical variables
        sched_oh = [0.0, 0.0, 0.0, 0.0]
        sched_oh[cfg_cls._SCHED_STR_TO_IDX[cfg.get_scheduler()]] = 1.0

        # Integer encoding of ordered categorical variables
        num_inference_steps_idx = cfg_cls.get_dimensions()["num_inference_steps"].index(cfg.get_num_inference_steps())
        resolution_idx = cfg_cls.get_dimensions()["resolution"].index(cfg.get_resolution())
        num_generated_images_idx = cfg_cls.get_dimensions()["num_generated_images"].index(cfg.get_num_generated_images())

        return [
            float(num_inference_steps_idx),
            float(resolution_idx),
            *sched_oh,
            float(num_generated_images_idx),
        ]
