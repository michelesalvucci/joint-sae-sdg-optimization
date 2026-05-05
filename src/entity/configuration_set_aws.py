from typing import override

from .configuration_set import ConfigurationSet


class ConfigurationSetAWS(ConfigurationSet):

    _INSTANCE_TYPE_STR_TO_IDX: dict[str, int] = {
        "g4dn.xlarge":  0,
        "g4dn.4xlarge": 1,
        "p3.2xlarge":   2,
        "g5.xlarge":    3,
        "g4dn.12xlarge": 4
    }

    _VCPU_PER_INSTANCE: dict[str, int] = {
        "g4dn.xlarge":  4,
        "g4dn.4xlarge": 16,
        "p3.2xlarge":   8,
        "g5.xlarge":    4,
        "g4dn.12xlarge": 48
    }

    _GPU_PER_INSTANCE: dict[str, int] = {
        "g4dn.xlarge":  1,
        "g4dn.4xlarge": 1,
        "p3.2xlarge":   1,
        "g5.xlarge":    1,
        "g4dn.12xlarge": 4
    }

    _MEM_MB_PER_INSTANCE: dict[str, int] = {
        "g4dn.xlarge":  16384,
        "g4dn.4xlarge": 65536,
        "p3.2xlarge":   62464,
        "g5.xlarge":    16384,
        "g4dn.12xlarge": 196608
    }

    # _VCPU_CONTRAINTS = {
    #     "On-Demand": {"g": 64, "p": 16},
    #     "Spot":      {"g": 8, "p": 8},
    # }

    _VCPU_CONTRAINTS = {
        "On-Demand": {"g": 768, "p": 768},
        "Spot":      {"g": 64, "p": 768},
    }

    _PRICING_STRATEGY_STR_TO_IDX: dict[str, int] = {
        "On-Demand":  0,
        "Spot":       1
    }
    _STORAGE_TYPE_STR_TO_IDX: dict[str, int] = {
        "S3 Standard":  0,   # Object Storage (S3)
        "EBS gp3": 1,   # Block Storage  (EBS)
        "EBS io2": 2,   # Block Storage  (EBS)
        "EFS bursting": 3,   # File Storage   (EFS)
    }

    _multi_instances_infeasible_storage_indices = {1, 2}

    def __init__(
        self,
        num_inference_steps,
        resolution,
        scheduler,
        num_generated_images:  int = 100,  # N synthetic images for YOLOv7 training
        generator_instance_type:        int = 0,   # index → g4dn.xlarge
        evaluator_instance_type:        int = 0,   # index → g4dn.xlarge
        pricing_strategy:     int = 0,   # index → On-Demand
        compute_units:        int = 1,   # actual value: 1 parallel unit
        storage_type:         int = 0,   # index → S3
    ):
        super().__init__(
            num_inference_steps=num_inference_steps,
            resolution=resolution,
            scheduler=scheduler,
            num_generated_images=num_generated_images,
            generator_instance_type=generator_instance_type,
            evaluator_instance_type=evaluator_instance_type,
            pricing_strategy=pricing_strategy,
            compute_units=compute_units,
            storage_type=storage_type
        )

    @override
    def violate_storage_constraint(self) -> bool:
        return self._compute_units > 1 and self._storage_type in self._multi_instances_infeasible_storage_indices

    @override
    def max_compute_violation(self) -> float:
        max_violation_gen = (self._VCPU_PER_INSTANCE["g4dn.12xlarge"] * max(self._compute_values)) - self._VCPU_CONTRAINTS["Spot"]["g"]
        max_violation_eval = self._VCPU_PER_INSTANCE["g4dn.12xlarge"] - self._VCPU_CONTRAINTS["Spot"]["g"]
        max_gross_violation = max_violation_gen + max_violation_eval
        return max_gross_violation
