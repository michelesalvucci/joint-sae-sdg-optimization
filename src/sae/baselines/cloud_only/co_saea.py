from pathlib import Path
import sys
from typing import override

sys.path.append(str(Path(__file__).resolve().parent.parent))
from sae_algorithm import SaeAlgorithm
from co_generation import CloudOnlyGeneration
from co_surrogate_models import CloudOnlyRandomForestSurrogate


class CloudOnlySaeAlgorithm(SaeAlgorithm[CloudOnlyGeneration, CloudOnlyRandomForestSurrogate]):
    
    def __init__(self, state: dict = {}) -> None:
        super().__init__(state=state)

    @override
    def surrogate_model(self):
        return CloudOnlyRandomForestSurrogate()

    @override
    def generation(self):
        return CloudOnlyGeneration()
