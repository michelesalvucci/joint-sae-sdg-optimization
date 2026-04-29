from pathlib import Path
import sys
from typing import override

sys.path.append(str(Path(__file__).resolve().parent.parent))
from sae_algorithm import SaeAlgorithm
from model_only_generation import ModelOnlyGeneration
from baselines.model_only.model_only_surrogate_models import ModelOnlyRandomForestSurrogate


class ModelOnlySaeAlgorithm(SaeAlgorithm[ModelOnlyGeneration, ModelOnlyRandomForestSurrogate]):
    
    def __init__(self, state: dict = {}) -> None:
        super().__init__(state=state)

    @override
    def surrogate_model(self):
        return ModelOnlyRandomForestSurrogate()

    @override
    def generation(self):
        return ModelOnlyGeneration()
