from typing import override
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from entity.configuration_set import ConfigurationSet
from surrogate_models import SurrogateModel


class CloudOnlyRandomForestSurrogate(SurrogateModel):

    def __init__(self, random_state: int = 42) -> None:
        super().__init__(random_state=random_state)

    @override
    def _config_to_features(self, cfg: ConfigurationSet) -> list[float]:
        cfg_cls = type(cfg)

        # Integer encoding of ordered categorical variables
        gen_vcpus_idx = cfg_cls._generator_vcpus_values.index(cfg._generator_vcpus)
        gen_gpu_oh = [0.0] * len(cfg_cls._generator_gpu_type)
        gen_gpu_oh[cfg._generator_gpu_type] = 1.0

        eval_vcpus_idx = cfg_cls._evaluator_vcpus_values.index(cfg._evaluator_vcpus)
        eval_gpu_oh = [0.0] * len(cfg_cls._evaluator_gpu_type)
        eval_gpu_oh[cfg._evaluator_gpu_type] = 1.0

        compute_units_idx = cfg_cls._compute_values.index(cfg.get_compute_units())

        # One-hot-encoding of not-ordered categorical variables
        storage_oh = [0.0, 0.0, 0.0, 0.0]
        storage_oh[cfg_cls._STORAGE_TYPE_STR_TO_IDX[cfg.get_storage_type()]] = 1.0

        return [
            float(gen_vcpus_idx),
            *gen_gpu_oh,
            float(eval_vcpus_idx),
            *eval_gpu_oh,
            float(compute_units_idx),
            *storage_oh,
        ]
