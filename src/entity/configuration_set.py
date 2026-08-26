from abc import abstractmethod

class ConfigurationSet:

    @staticmethod
    def get_dimensions() -> dict[str, list]:
        return {}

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

    """
        Utilities
    """
    @staticmethod
    def total_combinations() -> int:
        total = 1
        for dim_values in ConfigurationSet.get_dimensions().values():
            total *= len(dim_values)
        return total

    @abstractmethod
    def encode(self):
        raise NotImplementedError

    @staticmethod
    def decode(encoded_str):
        raise NotImplementedError

    @staticmethod
    def parameters_distribution() -> list[tuple[str, list, callable]]:
        return []
