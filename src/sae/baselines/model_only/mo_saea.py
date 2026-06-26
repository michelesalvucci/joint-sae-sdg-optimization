from pathlib import Path
import sys
from typing import override

sys.path.append(str(Path(__file__).resolve().parent.parent))
from sae_algorithm import SaeAlgorithm
from baselines.model_only.mo_surrogate_models import ModelOnlyRandomForestSurrogate
from baselines.model_only.mo_generation import ModelOnlyGeneration


class ModelOnlySaeAlgorithm(SaeAlgorithm[ModelOnlyGeneration, ModelOnlyRandomForestSurrogate]):
    
    def __init__(self, state: dict = {}) -> None:
        super().__init__(state=state)

    @override
    def surrogate_model(self, random_state: int):
        return ModelOnlyRandomForestSurrogate(random_state=random_state)

    @override
    def generation_manager(self, crossover_seed: int, mutation_seed: int, ranking_seed: int,
                   parent_sampler_seed: int) -> ModelOnlyGeneration:
        return ModelOnlyGeneration(crossover_seed=crossover_seed, mutation_seed=mutation_seed, ranking_seed=ranking_seed,
                                 parent_sampler_seed=parent_sampler_seed)
