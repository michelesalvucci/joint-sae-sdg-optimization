from pathlib import Path
import sys
from typing import override

sys.path.append(str(Path(__file__).resolve().parent.parent))
from sae_algorithm import SaeAlgorithm
from baselines.cloud_only.co_generation import CloudOnlyGeneration
from baselines.cloud_only.co_surrogate_models import CloudOnlyRandomForestSurrogate


class CloudOnlySaeAlgorithm(SaeAlgorithm[CloudOnlyGeneration, CloudOnlyRandomForestSurrogate]):
    
    def __init__(self, state: dict = {}) -> None:
        super().__init__(state=state)

    @override
    def surrogate_model(self, random_state: int):
        return CloudOnlyRandomForestSurrogate(random_state=random_state)

    @override
    def generation_manager(self, crossover_seed: int, mutation_seed: int, ranking_seed: int,
                   parent_sampler_seed: int) -> CloudOnlyGeneration:
        return CloudOnlyGeneration(crossover_seed=crossover_seed, mutation_seed=mutation_seed, ranking_seed=ranking_seed,
                                 parent_sampler_seed=parent_sampler_seed)

