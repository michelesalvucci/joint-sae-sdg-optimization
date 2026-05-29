from abc import abstractmethod


KEYS = {
    "num_inference_steps", "resolution", "scheduler", "num_generated_images",
    "generator_vcpus", "generator_gpu_type",
    "evaluator_vcpus", "evaluator_gpu_type",
    "compute_units", "storage_type",
}


class ConfigurationSet:
    # Str to idx
    _SCHED_STR_TO_IDX: dict[str, int] = {"Euler": 0, "DDIM": 1, "DPM": 2, "UNIPC": 3}

    """Discrete variables"""
    # Model parameters - 180 combinations
    _num_inference_steps_values = [4, 10, 25, 50, 100]
    _resolution_values          = [256, 512, 640]         # 256 e 512 presi da GeoDiffusion, 640 da Ultarlytics YOLOv8
    _scheduler_values           = [0, 1, 2, 3]
    _num_generated_images_values = [50, 75, 100]
    # Cloud parameters
    _generator_vcpus_values      = [4, 8, 16, 32]        # vCPU count options
    _generator_gpu_type          = [0, 1, 2, 3]          # GPU type index: 0=T4, 1=A10G, 2=L4 Tensor Core, 3=L40S Tensor Core
    _evaluator_vcpus_values      = [4, 8, 16, 32]        # vCPU count options
    _evaluator_gpu_type          = [0, 1, 2, 3]          # GPU type index: 0=T4, 1=A10G, 2=L4 Tensor Core, 3=L40S Tensor Core
    _compute_values              = [1, 2, 3, 4]          # parallel compute / GPU replica count
    _storage_type_values         = [0, 1, 2, 3]          # indices into _STORAGE_TYPE_STR_TO_IDX


    def __init__(
        self, num_inference_steps, resolution, scheduler, num_generated_images,
        generator_vcpus, generator_gpu_type,
        evaluator_vcpus, evaluator_gpu_type,
        compute_units, storage_type):
        self._num_inference_steps = num_inference_steps
        self._resolution = resolution
        self._scheduler = scheduler
        self._num_generated_images = num_generated_images
        # Cloud
        self._generator_vcpus      = generator_vcpus
        self._generator_gpu_type   = generator_gpu_type
        self._evaluator_vcpus      = evaluator_vcpus
        self._evaluator_gpu_type   = evaluator_gpu_type
        self._compute_units        = compute_units
        self._storage_type         = storage_type

    def compute_feasibility(self) -> bool:
        return not self.constraint_violations_score() > 0.0
    
    def constraint_violations_score(self) -> float:
        score = 0.0
        if self.violate_storage_constraint():
            score += self.max_compute_violation()
        elif self.violate_compute_constraint() > 0:
            score += self.violate_compute_constraint()

        return round(score / self.max_compute_violation(), 2)

    @abstractmethod
    def violate_compute_constraint(self) -> float:
        raise NotImplementedError

    @abstractmethod
    def violate_storage_constraint(self) -> bool:
        raise NotImplementedError
    
    @abstractmethod
    def max_compute_violation(self) -> bool:
        raise NotImplementedError
    
    @abstractmethod
    def generator_and_evaluator_overlap(self) -> bool:
        raise NotImplementedError
    
    @abstractmethod
    def max_requested_vcpus(self) -> int:
        raise NotImplementedError
    
    @property
    @abstractmethod
    def _STORAGE_TYPE_STR_TO_IDX(self) -> dict[str, int]:
        raise NotImplementedError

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

    @abstractmethod
    def get_generator_instance_type(self) -> str:
        raise NotImplementedError

    def get_instance_type(self) -> str:
        """Backward-compatible getter: use generator instance type as primary."""
        return self.get_generator_instance_type()

    @abstractmethod
    def get_evaluator_instance_type(self) -> str:
        raise NotImplementedError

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

    """ Utilities """
    @staticmethod
    def total_combinations() -> int:
        """Return the total number of distinct configurations in the search space.
        """
        return (
            len(ConfigurationSet._num_inference_steps_values)
            * len(ConfigurationSet._resolution_values)
            * len(ConfigurationSet._scheduler_values)
            * len(ConfigurationSet._num_generated_images_values)
            * len(ConfigurationSet._generator_vcpus_values)
            * len(ConfigurationSet._generator_gpu_type)
            * len(ConfigurationSet._evaluator_vcpus_values)
            * len(ConfigurationSet._evaluator_gpu_type)
            * len(ConfigurationSet._compute_values)
            * len(ConfigurationSet._storage_type_values)
        )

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
        elif scheduler_token in ConfigurationSet._SCHED_STR_TO_IDX:
            scheduler = ConfigurationSet._SCHED_STR_TO_IDX[scheduler_token]
        else:
            raise ValueError(f"Unknown scheduler: {scheduler_token}")

        num_generated_images = int(by_prefix.get("nimgs", "100"))
        generator_vcpus = int(by_prefix.get("gvcpus", "4"))
        generator_gpu_type = int(by_prefix.get("ggpu", "0"))
        evaluator_vcpus = int(by_prefix.get("evcpus", "4"))
        evaluator_gpu_type = int(by_prefix.get("egpu", "0"))
        compute_units = int(by_prefix.get("compute", "1"))
        storage_type = int(by_prefix.get("stype", "0"))


        return ConfigurationSet(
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
