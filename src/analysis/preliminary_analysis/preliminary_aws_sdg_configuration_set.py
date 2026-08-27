from typing import override
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from entity.aws_sdg_configuration_set import AwsSdgConfigurationSet


class PreliminaryAwsSdgConfigurationSet(AwsSdgConfigurationSet):

    def __init__(self, **kwargs):
        self._num_inference_steps = kwargs.get("num_inference_steps")
        self._resolution           = kwargs.get("resolution")
        self._scheduler            = kwargs.get("scheduler")
        self._num_generated_images = kwargs.get("num_generated_images")
        self._generator_gpu_type   = kwargs.get("generator_instance_type")
        self._evaluator_gpu_type   = kwargs.get("evaluator_instance_type")
        self._compute_units        = kwargs.get("compute_units")
        self._storage_type         = kwargs.get("storage_type")
        self._pricing_strategy     = kwargs.get("pricing_strategy")

    @override
    @staticmethod
    def get_dimensions() -> dict[str, list]:
        base_dimensions = AwsSdgConfigurationSet.get_dimensions()
        return {
            "num_inference_steps": base_dimensions["num_inference_steps"],
            "resolution": base_dimensions["resolution"],
            "scheduler": base_dimensions["scheduler"],
            "num_generated_images": [100, 200, 500, 1000],
            "generator_instance_type": [0, 1, 2, 3],
            "evaluator_instance_type": [0, 1, 2, 3],
            "pricing_strategy": [0, 1],
            "compute_units": [1, 2, 4],
            "storage_type": base_dimensions["storage_type"],
        }

    @override
    def violate_compute_constraint(self) -> bool:
        # For preliminary analysis, we ignore the compute constraint.
        return False