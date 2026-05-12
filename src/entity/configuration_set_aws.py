from typing import override

from .configuration_set import ConfigurationSet


class ConfigurationSetAWS(ConfigurationSet):

    _INSTANCE_TYPE_STR_TO_IDX: dict[str, int] = {
        "g4dn.xlarge":  0,
        "g4dn.4xlarge": 1,
        "g5.xlarge":    2,
        "g4dn.12xlarge": 3
    }

    _VCPU_PER_INSTANCE: dict[str, int] = {
        "g4dn.xlarge":  4,
        "g4dn.4xlarge": 16,
        "g5.xlarge":    4,
        "g4dn.12xlarge": 48
    }

    _GPU_PER_INSTANCE: dict[str, int] = {
        "g4dn.xlarge":  1,
        "g4dn.4xlarge": 1,
        "g5.xlarge":    1,
        "g4dn.12xlarge": 4
    }

    _MEM_MB_PER_INSTANCE: dict[str, int] = {
        "g4dn.xlarge":  16384,
        "g4dn.4xlarge": 65536,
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
    def violate_compute_constraint(self) -> float:
        available_vcpus = self._VCPU_CONTRAINTS[self.get_pricing_strategy()]["g"]

        requested_vcpus_gen = self.__requested_vcpus_gen()
        requested_vcpus_eval = self._VCPU_PER_INSTANCE[self.get_evaluator_instance_type()]

        if self.generator_and_evaluator_overlap():
            requested_vcpus = requested_vcpus_gen + requested_vcpus_eval
            return max(0, requested_vcpus - available_vcpus)
 
        return max(0, max(requested_vcpus_gen, requested_vcpus_eval) - available_vcpus)

    @override
    def violate_storage_constraint(self) -> bool:
        return self._compute_units > 1 and self._storage_type in self._multi_instances_infeasible_storage_indices

    @override
    def max_compute_violation(self) -> float:
        _max_vcpu_requestable_gen = max(self._VCPU_PER_INSTANCE["g4dn.12xlarge"], self._VCPU_PER_INSTANCE["g4dn.4xlarge"] * self._compute_units)
        _max_vcpu_requestable_eval = self._VCPU_PER_INSTANCE["g4dn.12xlarge"]
        _lower_bound_gen = self._VCPU_CONTRAINTS["Spot"]["g"]

        return _max_vcpu_requestable_gen + _max_vcpu_requestable_eval - _lower_bound_gen
    
    @override
    def generator_and_evaluator_overlap(self) -> bool:
        # Storage type is EBS
        return self._storage_type in {1, 2}
    
    @override
    def max_requested_vcpus(self) -> int:
        requested_vcpus_gen = self.__requested_vcpus_gen()
        requested_vcpus_eval = self._VCPU_PER_INSTANCE[self.get_evaluator_instance_type()]
        if self.generator_and_evaluator_overlap():
            return requested_vcpus_gen + requested_vcpus_eval
        else:
            return max(requested_vcpus_gen, requested_vcpus_eval)
        
    def __requested_vcpus_gen(self) -> int:
        if self.get_generator_instance_type() == "g4dn.12xlarge":
            return self._VCPU_PER_INSTANCE[self.get_generator_instance_type()]
        else:
            return self._VCPU_PER_INSTANCE[self.get_generator_instance_type()] * self._compute_units

