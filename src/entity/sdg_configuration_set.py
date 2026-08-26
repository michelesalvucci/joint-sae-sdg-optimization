from typing import override
from .configuration_set import ConfigurationSet


class SdgConfigurationSet(ConfigurationSet):
    # Str to idx
    _SCHED_STR_TO_IDX: dict[str, int] = {"Euler": 0, "DDIM": 1, "DPM": 2, "UNIPC": 3}

    def __init__(
        self, num_inference_steps, resolution, scheduler, num_generated_images):
        self._num_inference_steps = num_inference_steps
        self._resolution = resolution
        self._scheduler = scheduler
        self._num_generated_images = num_generated_images

    @override
    @staticmethod
    def get_dimensions() -> dict[str, list]:
        return {
            "num_inference_steps": [4, 10, 25, 50, 100],
            "resolution": [256, 512, 640],
            "scheduler": [0, 1, 2, 3],
            "num_generated_images": [50, 75, 100]
        }

    """ Getters """
    def get_num_inference_steps(self):
        return self._num_inference_steps

    def get_resolution(self):
        return self._resolution

    def get_scheduler(self):
        if self._scheduler == 0:
            return "Euler"
        elif self._scheduler == 1:
            return "DDIM"
        elif self._scheduler == 2:
            return "DPM"
        elif self._scheduler == 3:
            return "UNIPC"
        else:
            raise ValueError(f"Unknown scheduler index: {self._scheduler}")

    def get_num_generated_images(self) -> int:
        """Return the number of synthetic images generated per run (N for YOLOv7 training)."""
        return self._num_generated_images

