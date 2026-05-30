
import pickle
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))   # src/sae
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))  # src

from generation_manager import GenerationManager, Individual
from monitoring.file_manager import write_pareto_front_to_csv
from entity.configuration_set_aws import ConfigurationSetAWS

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
_DATA_DIR = _REPO_ROOT / "data"
_CHECKPOINT_DIR = _REPO_ROOT / "results" / "R2" / "checkpoints"
_CSV_PATH = _DATA_DIR / "model_onnly_random_search_samples.csv"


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
    return state["surrogate"]


def _load_configurations() -> list[ConfigurationSetAWS]:
    df = pd.read_csv(_CSV_PATH)
    configs = []
    for _, row in df.iterrows():
        configs.append(ConfigurationSetAWS(
            num_inference_steps=int(row["num_inference_steps"]),
            resolution=int(row["resolution"]),
            scheduler=int(row["scheduler"]),
            num_generated_images=int(row["num_generated_images"]),
            generator_vcpus=int(row["generator_vcpus"]),
            generator_gpu_type=int(row["generator_gpu_type"]),
            evaluator_vcpus=int(row["evaluator_vcpus"]),
            evaluator_gpu_type=int(row["evaluator_gpu_type"]),
            compute_units=int(row["compute_units"]),
            storage_type=int(row["storage_type"]),
        ))
    return configs


def _compute_pareto_front(individuals: list[Individual]) -> list[Individual]:
    pareto_front = []
    for i in individuals:
        dominated = any(
            GenerationManager.assess_pareto_dominance(j, i)
            for j in individuals
            if j is not i
        )
        if not dominated:
            pareto_front.append(i)
    return pareto_front


def run():
    surrogate = _load_latest_surrogate()
    configs = _load_configurations()
    print(f"Loaded {len(configs)} configurations from {_CSV_PATH.name}")

    individuals: list[Individual] = []
    for cfg in configs:
        accuracy = surrogate.predict_accuracy(cfg)
        runtime  = surrogate.predict_runtime(cfg)
        cost     = surrogate.predict_cost(cfg)
        individuals.append(Individual(
            config=cfg,
            accuracy=accuracy,
            runtime=runtime,
            cost=cost,
        ))

    pareto_front = _compute_pareto_front(individuals)
    print(f"Pareto front size: {len(pareto_front)}")
    for ind in pareto_front:
        print(f"  acc={ind.accuracy:.4f}  runtime={ind.runtime:.1f}s  cost=${ind.cost:.4f}"
              f"  steps={ind.config.get_num_inference_steps()}"
              f"  res={ind.config.get_resolution()}"
              f"  sched={ind.config.get_scheduler()}"
              f"  nimgs={ind.config.get_num_generated_images()}")

    write_pareto_front_to_csv(pareto_front)


if __name__ == "__main__":
    run()

