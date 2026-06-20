from typing import override
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from entity.configuration_set import ConfigurationSet
from surrogate_models import SurrogateModel


class ModelOnlyRandomForestSurrogate(SurrogateModel):

    def __init__(self, random_state: int = 42) -> None:
        super().__init__(random_state=random_state)

    @override
    def _config_to_features(self, cfg: ConfigurationSet) -> list[float]:
        cfg_cls = type(cfg)

        # One-hot-encoding of not-ordered categorical variables
        sched_oh = [0.0, 0.0, 0.0, 0.0]
        sched_oh[ConfigurationSet._SCHED_STR_TO_IDX[cfg.get_scheduler()]] = 1.0

        # Integer encoding of ordered categorical variables
        num_inference_steps_idx = cfg_cls._num_inference_steps_values.index(cfg.get_num_inference_steps())
        resolution_idx = cfg_cls._resolution_values.index(cfg.get_resolution())
        num_generated_images_idx = cfg_cls._num_generated_images_values.index(cfg.get_num_generated_images())

        return [
            float(num_inference_steps_idx),
            float(resolution_idx),
            *sched_oh,
            float(num_generated_images_idx),
        ]
