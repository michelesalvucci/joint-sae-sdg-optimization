
from pathlib import Path
import sys
from typing import override

from ablation_studies.a1_linear_model.surrogate_models import LinearModelSurrogate
sys.path.append(str(Path(__file__).resolve().parent.parent))
from sae_algorithm import SaeAlgorithm
from generation_manager import GenerationManager


class LinearBasedSaeAlgorithm(SaeAlgorithm[GenerationManager, LinearModelSurrogate]):
    
    def __init__(self, state: dict = {}) -> None:
        super().__init__(state=state)

    @override
    def surrogate_model(self, random_state: int):
        return LinearModelSurrogate(random_state=random_state)
