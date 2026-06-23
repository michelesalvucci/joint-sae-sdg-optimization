from pathlib import Path
import sys
from typing import override

sys.path.append(str(Path(__file__).resolve().parent.parent))
from sae_algorithm import SaeAlgorithm
from mo_generation import ModelOnlyGeneration
from mo_surrogate_models import ModelOnlyRandomForestSurrogate


class ModelOnlySaeAlgorithm(SaeAlgorithm[ModelOnlyGeneration, ModelOnlyRandomForestSurrogate]):
    
    def __init__(self, state: dict = {}) -> None:
        super().__init__(state=state)

    @override
    def surrogate_model(self):
        return ModelOnlyRandomForestSurrogate()

    @override
    def generation_manager(self, crossover_seed: int, mutation_seed: int, ranking_seed: int,
                   parent_sampler_seed: int) -> T:
        return ModelOnlyGeneration(crossover_seed=crossover_seed, mutation_seed=mutation_seed, ranking_seed=ranking_seed,
                                 parent_sampler_seed=parent_sampler_seed)
