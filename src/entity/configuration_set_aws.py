from typing import override

from .configuration_set import ConfigurationSet


class ConfigurationSetAWS(ConfigurationSet):

    _GPU_TYPE_STR_TO_IDX: dict[str, int] = {
        "T4":              0,
        "A100G":           1,
        "L4 Tensor Core":  2,
        "L40S Tensor Core": 3,
    }

    _VCPUS_GPU_TO_INSTANCE: dict[tuple, str] = {
        (4,  0): "g4dn.xlarge",  (8,  0): "g4dn.2xlarge",
        (16, 0): "g4dn.4xlarge", (32, 0): "g4dn.8xlarge",
        (4,  1): "p4d.xlarge",   (8,  1): "p4d.2xlarge",
        (16, 1): "p4d.4xlarge",  (32, 1): "p4d.8xlarge",
        (4,  2): "g6.xlarge",    (8,  2): "g6.2xlarge",
        (16, 2): "g6.4xlarge",   (32, 2): "g6.8xlarge",
        (4,  3): "g6e.xlarge",   (8,  3): "g6e.2xlarge",
        (16, 3): "g6e.4xlarge",  (32, 3): "g6e.8xlarge",
    }

    _VCPU_PER_INSTANCE: dict[str, int] = {
        "g4dn.xlarge":  4,  "g4dn.2xlarge": 8,  "g4dn.4xlarge": 16, "g4dn.8xlarge": 32,
        "p4d.xlarge":   4,  "p4d.2xlarge":  8,  "p4d.4xlarge":  16, "p4d.8xlarge":  32,
        "g6.xlarge":    4,  "g6.2xlarge":   8,  "g6.4xlarge":   16, "g6.8xlarge":   32,
        "g6e.xlarge":   4,  "g6e.2xlarge":  8,  "g6e.4xlarge":  16, "g6e.8xlarge":  32,
        # kept for backward compat
        "g4dn.12xlarge": 48, "g4dn.16xlarge": 64,
        "g5.xlarge": 4, "g5.2xlarge": 8, "g5.4xlarge": 16, "g5.8xlarge": 32,
        "g5.12xlarge": 48, "g5.16xlarge": 64,
        "g6.16xlarge": 64, "g6e.16xlarge": 64,
        "g6f.large": 2, "gr6f.4xlarge": 16,
    }

    """ 
        G4ad: not considerd since they don't have corresponding Azure isntances using AMD Radeon
        g6: don't have Azure corresponding, but though specifically for graphics tasks, azure will explore more values among the other families
        g6e: explicitly meant for diffusion tasks, but don't have Azure corresponding (same as above)

        -- low requirement
        "g6f.large": 2 vCPU (up to 8), fractional 1/8 GPU - L4 Tensor Core GPU
        "g6.xlarge": 4 vCPU (up to 16), 1 GPU - L4 Tensor Core GPU
        "g6e.xlarge": 4 vCPU (up to 16), 1 GPU - L4 Tensor Core GPU
        "g4dn.xlarge" : 4 vCPU (up to 16), 1 GPU - T4 GPU

        -- high requirement, single GPU
        "g6.4xlarge": 16 vCPU (up to 64), 1 GPU - L4 Tensor Core GPU
        "g6e.4xlarge": 16 vCPU (up to 64), 1 GPU - L40S Tensor Core GPU
    """

    _GPU_PER_INSTANCE: dict[str, int] = {
        "g4dn.xlarge":  1, "g4dn.2xlarge":  1, "g4dn.4xlarge":  1, "g4dn.8xlarge":  1,
        "p4d.xlarge":   1, "p4d.2xlarge":   1, "p4d.4xlarge":   1, "p4d.8xlarge":   1,
        "g6.xlarge":    1, "g6.2xlarge":    1, "g6.4xlarge":    1, "g6.8xlarge":    1,
        "g6e.xlarge":   1, "g6e.2xlarge":   1, "g6e.4xlarge":   1, "g6e.8xlarge":   1,
    }

    _MEM_MB_PER_INSTANCE: dict[str, int] = {
        "g4dn.xlarge":  16384,
        "g4dn.4xlarge": 65536,
        "g5.xlarge":    16384,
        "g4dn.12xlarge": 196608
    }

    _VCPU_CONTRAINTS = {
        "g": 64
    }

    # _VCPU_CONTRAINTS = {
    #     "On-Demand": {"g": 768, "p": 768},
    #     "Spot":      {"g": 64, "p": 768},
    # }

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
        num_generated_images:   int = 100,
        generator_vcpus:        int = 4,   # vCPU count
        generator_gpu_type:     int = 0,   # 0=T4, 1=A10G, 2=L4, 3=L40S
        evaluator_vcpus:        int = 4,   # vCPU count
        evaluator_gpu_type:     int = 0,   # 0=T4, 1=A10G, 2=L4, 3=L40S
        compute_units:          int = 1,   # actual value: 1 parallel unit
        storage_type:           int = 0,   # index → S3
    ):
        super().__init__(
            num_inference_steps=num_inference_steps,
            resolution=resolution,
            scheduler=scheduler,
            num_generated_images=num_generated_images,
            generator_vcpus=generator_vcpus,
            generator_gpu_type=generator_gpu_type,
            evaluator_vcpus=evaluator_vcpus,
            evaluator_gpu_type=evaluator_gpu_type,
            compute_units=compute_units,
            storage_type=storage_type
        )

    @override
    def get_generator_instance_type(self) -> str:
        return self._VCPUS_GPU_TO_INSTANCE.get(
            (self._generator_vcpus, self._generator_gpu_type), "g4dn.xlarge"
        )

    @override
    def get_evaluator_instance_type(self) -> str:
        return self._VCPUS_GPU_TO_INSTANCE.get(
            (self._evaluator_vcpus, self._evaluator_gpu_type), "g4dn.xlarge"
        )
    
    @override
    def get_generator_gpu_type(self) -> str:
        return list(self._GPU_TYPE_STR_TO_IDX.keys())[self._generator_gpu_type]
    
    @override
    def get_evaluator_gpu_type(self) -> str:
        return list(self._GPU_TYPE_STR_TO_IDX.keys())[self._evaluator_gpu_type]

    @override
    def violate_compute_constraint(self) -> float:
        available_vcpus = self._VCPU_CONTRAINTS["g"]

        requested_vcpus_gen = self.__requested_vcpus_gen()
        requested_vcpus_eval = self._evaluator_vcpus

        if self.generator_and_evaluator_overlap():
            requested_vcpus = requested_vcpus_gen + requested_vcpus_eval
            return max(0, requested_vcpus - available_vcpus)
 
        return max(0, max(requested_vcpus_gen, requested_vcpus_eval) - available_vcpus)

    @override
    def violate_storage_constraint(self) -> bool:
        return self._compute_units > 1 and self._storage_type in self._multi_instances_infeasible_storage_indices

    @override
    def max_compute_violation(self) -> float:
        _max_vcpu_requestable_gen = max(
            max(ConfigurationSet._generator_vcpus_values),
            max(ConfigurationSet._generator_vcpus_values) * max(ConfigurationSet._compute_values)
        )
        _max_vcpu_requestable_eval = max(ConfigurationSet._evaluator_vcpus_values)
        _lower_bound_gen = self._VCPU_CONTRAINTS["g"]

        return _max_vcpu_requestable_gen + _max_vcpu_requestable_eval - _lower_bound_gen
    
    @override
    def generator_and_evaluator_overlap(self) -> bool:
        # Storage type is EBS
        return self._storage_type in {1, 2}
    
    @override
    def max_requested_vcpus(self) -> int:
        requested_vcpus_gen = self.__requested_vcpus_gen()
        requested_vcpus_eval = self._evaluator_vcpus
        if self.generator_and_evaluator_overlap():
            return requested_vcpus_gen + requested_vcpus_eval
        else:
            return max(requested_vcpus_gen, requested_vcpus_eval)
        
    def __requested_vcpus_gen(self) -> int:
        max_vcpus = max(ConfigurationSet._generator_vcpus_values)
        if self._generator_vcpus == max_vcpus:
            return self._generator_vcpus
        return self._generator_vcpus * self._compute_units

