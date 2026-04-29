
from pathlib import Path
import sys
from typing import override

from ablation_studies.a1_linear_model.surrogate_models import LinearModelSurrogate
sys.path.append(str(Path(__file__).resolve().parent.parent))
from sae_algorithm import SaeAlgorithm
from generation import Generation


class LinearBasedSaeAlgorithm(SaeAlgorithm[Generation, LinearModelSurrogate]):
    
    def __init__(self, state: dict = {}) -> None:
        super().__init__(state=state)

    @override
    def surrogate_model(self):
        return LinearModelSurrogate()
