from typing import override

from .sdg_configuration_set import SdgConfigurationSet


class AwsSdgConfigurationSet(SdgConfigurationSet):

    _GPU_TYPE_STR_TO_IDX: dict[str, int] = {
        "T4":               0,
        "A10G":             1,
        "L4 Tensor Core":   2,
        "L40S Tensor Core": 3,
    }

    _VCPUS_GPU_TO_INSTANCE: dict[tuple, str] = {
        (4,  0): "g4dn.xlarge",  (8,  0): "g4dn.2xlarge",
        (16, 0): "g4dn.4xlarge", (32, 0): "g4dn.8xlarge",
        (4,  1): "g5.xlarge",    (8,  1): "g5.2xlarge",
        (16, 1): "g5.4xlarge",   (32, 1): "g5.8xlarge",
        (4,  2): "g6.xlarge",    (8,  2): "g6.2xlarge",
        (16, 2): "g6.4xlarge",   (32, 2): "g6.8xlarge",
        (4,  3): "g6e.xlarge",   (8,  3): "g6e.2xlarge",
        (16, 3): "g6e.4xlarge",  (32, 3): "g6e.8xlarge",
    }

    _VCPU_PER_INSTANCE: dict[str, int] = {
        "g4dn.xlarge":  4,  "g4dn.2xlarge": 8,  "g4dn.4xlarge": 16, "g4dn.8xlarge": 32,
        "g5.xlarge":    4,  "g5.2xlarge":   8,  "g5.4xlarge":   16, "g5.8xlarge":   32,
        "g6.xlarge":    4,  "g6.2xlarge":   8,  "g6.4xlarge":   16, "g6.8xlarge":   32,
        "g6e.xlarge":   4,  "g6e.2xlarge":  8,  "g6e.4xlarge":  16, "g6e.8xlarge":  32,
        # kept for backward compat
        "g4dn.12xlarge": 48, "g4dn.16xlarge": 64,
        "g5.12xlarge": 48, "g5.16xlarge": 64,
        "g6.16xlarge": 64, "g6e.16xlarge": 64,
        "g6f.large": 2, "g6f.4xlarge": 16,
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
        "g5.xlarge":    1, "g5.2xlarge":    1, "g5.4xlarge":    1, "g5.8xlarge":    1,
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

    _STORAGE_TYPE_STR_TO_IDX: dict[str, int] = {
        "S3 Standard":  0,   # Object Storage (S3)
        "EBS gp3": 1,   # Block Storage  (EBS)
        "EBS io2": 2,   # Block Storage  (EBS)
        "EFS bursting": 3,   # File Storage   (EFS)
    }

    aws_cloud_dimensions = {
        "generator_vcpus": [4, 8, 16, 32],    
        "generator_gpu_type": [0, 1, 2, 3],
        "evaluator_vcpus": [4, 8, 16, 32],
        "evaluator_gpu_type": [0, 1, 2, 3],
        "compute_units": [1, 2, 3, 4],
        "storage_type": [0, 1, 2, 3],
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
            num_generated_images=num_generated_images
        )

        self._generator_vcpus      = generator_vcpus
        self._generator_gpu_type   = generator_gpu_type
        self._evaluator_vcpus      = evaluator_vcpus
        self._evaluator_gpu_type   = evaluator_gpu_type
        self._compute_units        = compute_units
        self._storage_type         = storage_type

    @override
    @staticmethod
    def get_dimensions() -> dict[str, list]:
        base_dimensions = SdgConfigurationSet.get_dimensions()
        return {**base_dimensions, **AwsSdgConfigurationSet.aws_cloud_dimensions}

    """ Getters """
    def get_instance_type(self) -> str:
        """Backward-compatible getter: use generator instance type as primary."""
        return self.get_generator_instance_type()

    def get_generator_instance_type(self) -> str:
        return self._VCPUS_GPU_TO_INSTANCE.get(
            (self._generator_vcpus, self._generator_gpu_type), "g4dn.xlarge"
        )

    def get_evaluator_instance_type(self) -> str:
        return self._VCPUS_GPU_TO_INSTANCE.get(
            (self._evaluator_vcpus, self._evaluator_gpu_type), "g4dn.xlarge"
        )
 
    def get_generator_gpu_type(self) -> str:
        return list(self._GPU_TYPE_STR_TO_IDX.keys())[self._generator_gpu_type]

    def get_evaluator_gpu_type(self) -> str:
        return list(self._GPU_TYPE_STR_TO_IDX.keys())[self._evaluator_gpu_type]

    def get_generator_vcpus(self) -> int:
        return self._generator_vcpus

    def get_generator_gpu_type(self) -> int:
        return self._generator_gpu_type

    def get_evaluator_vcpus(self) -> int:
        return self._evaluator_vcpus

    def get_evaluator_gpu_type(self) -> int:
        return self._evaluator_gpu_type

    def get_compute_units(self) -> int:
        """Return the number of parallel compute units (GPU replicas): 1, 2, 4, or 8."""
        return self._compute_units

    def get_storage_type(self) -> str:
        """Return the storage tier string (e.g. 'S3 Standard', 'EBS gp3', 'EBS io2')."""
        reverse_map = {v: k for k, v in self._STORAGE_TYPE_STR_TO_IDX.items()}
        return reverse_map.get(self._storage_type, "S3")

    def get_storage_performance(self) -> str:
        """Return normalized storage performance class used by cost/IaC code."""
        storage_tier = self.get_storage_type()
        if storage_tier == "EBS io2":
            return "Performance"
        return "Standard"

    """ Feasibility violations """
    @override
    def violate_compute_constraint(self) -> float:
        available_vcpus = self._VCPU_CONTRAINTS["g"]

        requested_vcpus_gen = self._generator_vcpus * self._compute_units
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
            max(AwsSdgConfigurationSet.get_dimensions()["generator_vcpus"]),
            max(AwsSdgConfigurationSet.get_dimensions()["generator_vcpus"]) * max(AwsSdgConfigurationSet.get_dimensions()["compute_units"])
        )
        _max_vcpu_requestable_eval = max(AwsSdgConfigurationSet.get_dimensions()["evaluator_vcpus"])
        _lower_bound_gen = self._VCPU_CONTRAINTS["g"]

        return _max_vcpu_requestable_gen + _max_vcpu_requestable_eval - _lower_bound_gen
    
    @override
    def generator_and_evaluator_overlap(self) -> bool:
        # Storage type is EBS
        return self._storage_type in {1, 2}
    
    @override
    def max_requested_vcpus(self) -> int:
        requested_vcpus_gen = self._generator_vcpus * self._compute_units
        requested_vcpus_eval = self._evaluator_vcpus
        if self.generator_and_evaluator_overlap():
            return requested_vcpus_gen + requested_vcpus_eval
        else:
            return max(requested_vcpus_gen, requested_vcpus_eval)

    """ Utilities """
    @override
    def encode(self):
        return (
            f"steps{self._num_inference_steps}"
            f"_res{self._resolution}_sched{self._scheduler}"
            f"_nimgs{self._num_generated_images}"
            f"_gvcpus{self._generator_vcpus}_ggpu{self._generator_gpu_type}"
            f"_evcpus{self._evaluator_vcpus}_egpu{self._evaluator_gpu_type}"
            f"_compute{self._compute_units}_stype{self._storage_type}"
            f"_feasible{int(self.compute_feasibility())}"
        )

    @override
    @staticmethod
    def decode(encoded_str):
        parts = encoded_str.split('_')

        by_prefix: dict[str, str] = {}
        known_prefixes = (
            "steps",
            "res",
            "sched",
            "nimgs",
            "gvcpus",
            "ggpu",
            "evcpus",
            "egpu",
            "compute",
            "stype",
            "feasible"
        )
        for part in parts:
            for prefix in known_prefixes:
                if part.startswith(prefix):
                    by_prefix[prefix] = part[len(prefix):]
                    break

        num_inference_steps = int(by_prefix.get("steps", "4"))
        resolution = int(by_prefix.get("res", "256"))
        scheduler_token = by_prefix.get("sched", "0")

        # Backward-compatible: allow scheduler to be encoded as an int index.
        if scheduler_token.isdigit():
            scheduler = int(scheduler_token)
        elif scheduler_token in SdgConfigurationSet._SCHED_STR_TO_IDX:
            scheduler = SdgConfigurationSet._SCHED_STR_TO_IDX[scheduler_token]
        else:
            raise ValueError(f"Unknown scheduler: {scheduler_token}")

        num_generated_images = int(by_prefix.get("nimgs", "100"))
        generator_vcpus = int(by_prefix.get("gvcpus", "4"))
        generator_gpu_type = int(by_prefix.get("ggpu", "0"))
        evaluator_vcpus = int(by_prefix.get("evcpus", "4"))
        evaluator_gpu_type = int(by_prefix.get("egpu", "0"))
        compute_units = int(by_prefix.get("compute", "1"))
        storage_type = int(by_prefix.get("stype", "0"))


        return SdgConfigurationSet(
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

    @staticmethod
    @override
    def parameters_distribution() -> list[tuple[str, list, callable]]:
        return [(
            "Inference Steps",
            AwsSdgConfigurationSet.get_dimensions()["num_inference_steps"],
            lambda ind: ind.config.get_num_inference_steps(),
        ),
        (
            "Num Generated Images",
            AwsSdgConfigurationSet.get_dimensions()["num_generated_images"],
            lambda ind: ind.config.get_num_generated_images(),
        ),
        (
            "Resolution",
            AwsSdgConfigurationSet.get_dimensions()["resolution"],
            lambda ind: ind.config.get_resolution(),
        ),
        (
            "Scheduler",
            list(AwsSdgConfigurationSet._SCHED_STR_TO_IDX.keys()),
            lambda ind: ind.config.get_scheduler(),
        ),
        (
            "Generator vCPUs",
            AwsSdgConfigurationSet.get_dimensions()["generator_vcpus"],
            lambda ind: ind.config._generator_vcpus,
        ),
        (
            "Generator GPU Type",
            list(AwsSdgConfigurationSet.get_dimensions()["generator_gpu_type"]),
            lambda ind: ind.config.get_generator_gpu_type(),
        ),
        (
            "Evaluator vCPUs",
            AwsSdgConfigurationSet.get_dimensions()["evaluator_vcpus"],
            lambda ind: ind.config._evaluator_vcpus,
        ),
        (
            "Evaluator GPU Type",
            list(AwsSdgConfigurationSet.get_dimensions()["evaluator_gpu_type"]),
            lambda ind: ind.config.get_evaluator_gpu_type(),
        ),
        (
            "Compute Units",
            AwsSdgConfigurationSet.get_dimensions()["compute_units"],
            lambda ind: ind.config.get_compute_units(),
        ),
        (
            "Storage Type",
            list(AwsSdgConfigurationSet._STORAGE_TYPE_STR_TO_IDX.keys()),
            lambda ind: ind.config.get_storage_type(),
        )
    ]

