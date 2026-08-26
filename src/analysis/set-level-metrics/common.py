IDEAL_ACCURACY = 0.467
IDEAL_RUNTIME  = 728.52
IDEAL_COST     = 0.2260
WORST_ACCURACY = 0.2110
WORST_RUNTIME  = 8852.77
WORST_COST     = 9.3070

import numpy as np
from pathlib import Path
import pandas as pd
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from sae.generation_manager.generation_manager import Individual

RESULTS_PATH = Path(__file__).parent.parent.parent.parent / "results"

def normalize_front(front: list) -> np.ndarray:
    return np.array([
        [
            -((ind.accuracy - WORST_ACCURACY) / (IDEAL_ACCURACY - WORST_ACCURACY)),  # negated: maximization → minimization
            (ind.runtime  - IDEAL_RUNTIME)  /  (WORST_RUNTIME  - IDEAL_RUNTIME),
            (ind.cost     - IDEAL_COST)     /  (WORST_COST     - IDEAL_COST)
        ]
        for ind in front
    ])


def load_front(file_path: Path) -> list:
    df = pd.read_csv(file_path)
    return [
        Individual(config=None, accuracy=row.accuracy, runtime=row.runtime, cost=row.cost)
        for row in df.itertuples(index=False)
    ]
