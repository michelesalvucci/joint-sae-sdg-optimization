
import pickle
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))  # src/
sys.path.append(str(Path(__file__).resolve().parent.parent))        # src/sae/

from generation_manager import GenerationManager, Individual
from monitoring.file_manager import write_pareto_front_to_csv
from entity.configuration_set_aws import ConfigurationSetAWS

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
_DATA_DIR = _REPO_ROOT / "data"
_CHECKPOINT_DIR = _REPO_ROOT / "results" / "R2" / "checkpoints"

def _load_latest_surrogate():
    """Load the SurrogateModel from the most recent SAE checkpoint."""
    checkpoints = sorted(
        _CHECKPOINT_DIR.glob("checkpoint_fe*_gen*.pkl"),
        key=lambda p: (
            int(p.stem.split("_fe")[1].split("_gen")[0]),
            int(p.stem.split("_gen")[1]),
        ),
    )
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {_CHECKPOINT_DIR}")
    latest = checkpoints[-1]
    print(f"Loading surrogate from {latest.name}")
    with open(latest, "rb") as f:
        state = pickle.load(f)
    random_forest = state["surrogate"]

    # Save the random forest into a proper separate file here
    rf_path = _DATA_DIR / "trained_random_forest.pkl"
    with open(rf_path, "wb") as f:
        pickle.dump(random_forest, f)


if __name__ == "__main__":
    _load_latest_surrogate()
