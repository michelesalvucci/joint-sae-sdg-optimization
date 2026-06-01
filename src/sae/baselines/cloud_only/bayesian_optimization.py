import pickle
import sys
from itertools import product
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from scipy.stats import norm

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))  # src/
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))        # src/sae/
from entity.configuration_set import ConfigurationSet
from entity.configuration_set_aws import ConfigurationSetAWS
from sae.generation_manager import GenerationManager, Individual
from sae.monitoring.file_manager import write_pareto_front_to_csv

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
_DATA_DIR = _REPO_ROOT / "data"
_CHECKPOINT_DIR = _REPO_ROOT / "results" / "R2" / "checkpoints"

# Fixed model parameters
_FIXED_MODEL_PARAMS = {
    "num_inference_steps": 25,
    "resolution":          512,
    "scheduler":           2,
    "num_generated_images": 100,
}

# Cloud parameter space to optimize
_CLOUD_PARAM_VALUES = {
    "generator_vcpus":    ConfigurationSet._generator_vcpus_values,
    "generator_gpu_type": ConfigurationSet._generator_gpu_type,
    "evaluator_vcpus":    ConfigurationSet._evaluator_vcpus_values,
    "evaluator_gpu_type": ConfigurationSet._evaluator_gpu_type,
    "compute_units":      ConfigurationSet._compute_values,
    "storage_type":       ConfigurationSet._storage_type_values,
}


def _load_latest_surrogate():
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


def _build_candidate_pool() -> List[ConfigurationSetAWS]:
    """All feasible cloud configurations with fixed model parameters."""
    values = list(_CLOUD_PARAM_VALUES.values())
    candidates = []
    for combo in product(*values):
        cfg = ConfigurationSetAWS(
            **_FIXED_MODEL_PARAMS,
            generator_vcpus=combo[0],
            generator_gpu_type=combo[1],
            evaluator_vcpus=combo[2],
            evaluator_gpu_type=combo[3],
            compute_units=combo[4],
            storage_type=combo[5],
        )
        if cfg.compute_feasibility():
            candidates.append(cfg)
    return candidates


def _config_to_features(cfg: ConfigurationSetAWS) -> List[float]:
    return [
        cfg._generator_vcpus,
        cfg._generator_gpu_type,
        cfg._evaluator_vcpus,
        cfg._evaluator_gpu_type,
        cfg._compute_units,
        cfg._storage_type,
    ]


def _scalarize(accuracy: float, runtime: float, cost: float,
               acc_range: Tuple[float, float],
               run_range: Tuple[float, float],
               cost_range: Tuple[float, float]) -> float:
    """Normalize to [0,1] and compute weighted sum. Lower is better."""
    def _norm(v, lo, hi):
        return (v - lo) / (hi - lo + 1e-12)

    return (
        -_norm(accuracy, acc_range[0], acc_range[1])   # maximise accuracy
        + _norm(runtime,  run_range[0],  run_range[1])
        + _norm(cost,     cost_range[0], cost_range[1])
    )


def _expected_improvement(mu: np.ndarray, sigma: np.ndarray, y_best: float) -> np.ndarray:
    """EI for minimisation."""
    z = (y_best - mu) / (sigma + 1e-12)
    return (y_best - mu) * norm.cdf(z) + sigma * norm.pdf(z)


def _compute_pareto_front(individuals: List[Individual]) -> List[Individual]:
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


def sample(n_samples: int = 95, n_init: int = 10, seed: int = 58043) -> List[ConfigurationSetAWS]:
    rng = np.random.default_rng(seed)
    surrogate = _load_latest_surrogate()

    candidates = _build_candidate_pool()
    total_candidates = len(candidates)
    print(f"Feasible cloud candidates: {total_candidates}")

    n_samples = min(n_samples, total_candidates)

    # --- initial random sample ---
    init_indices = rng.choice(total_candidates, size=n_init, replace=False).tolist()
    visited_indices = set(init_indices)

    observations: List[Tuple[ConfigurationSetAWS, float, float, float]] = []
    for idx in init_indices:
        cfg = candidates[idx]
        acc  = surrogate.predict_accuracy(cfg)
        run  = surrogate.predict_runtime(cfg)
        cost = surrogate.predict_cost(cfg)
        observations.append((cfg, acc, run, cost))

    # --- BO loop ---
    for iteration in range(n_samples - n_init):
        accs   = [o[1] for o in observations]
        runs   = [o[2] for o in observations]
        costs  = [o[3] for o in observations]
        acc_range  = (min(accs),  max(accs))
        run_range  = (min(runs),  max(runs))
        cost_range = (min(costs), max(costs))

        y_obs = np.array([
            _scalarize(a, r, c, acc_range, run_range, cost_range)
            for _, a, r, c in observations
        ])
        X_obs = np.array([_config_to_features(o[0]) for o in observations])

        gp = GaussianProcessRegressor(
            kernel=Matern(nu=2.5),
            normalize_y=True,
            n_restarts_optimizer=5,
            random_state=int(rng.integers(1 << 31)),
        )
        gp.fit(X_obs, y_obs)

        unvisited = [i for i in range(total_candidates) if i not in visited_indices]
        X_cand = np.array([_config_to_features(candidates[i]) for i in unvisited])
        mu, sigma = gp.predict(X_cand, return_std=True)
        ei = _expected_improvement(mu, sigma, y_best=y_obs.min())

        best_local = int(np.argmax(ei))
        chosen_idx = unvisited[best_local]
        visited_indices.add(chosen_idx)

        cfg = candidates[chosen_idx]
        acc  = surrogate.predict_accuracy(cfg)
        run  = surrogate.predict_runtime(cfg)
        cost = surrogate.predict_cost(cfg)
        observations.append((cfg, acc, run, cost))

        if (iteration + 1) % 10 == 0:
            print(f"  BO iteration {iteration + 1}/{n_samples - n_init} complete")

    print(f"Generated {len(observations)} configurations via Bayesian optimisation.")
    return [o[0] for o in observations], observations


def extract_bo_samples(n_samples: int = 95, n_init: int = 10, seed: int = 58043):
    configs, observations = sample(n_samples=n_samples, n_init=n_init, seed=seed)

    rows = []
    for cfg, acc, run, cost in observations:
        feasible = cfg.compute_feasibility()
        rows.append({
            "num_inference_steps":     cfg.get_num_inference_steps(),
            "resolution":              cfg.get_resolution(),
            "scheduler":               cfg._scheduler,
            "scheduler_value":         cfg.get_scheduler(),
            "num_generated_images":    cfg.get_num_generated_images(),
            "generator_vcpus":         cfg._generator_vcpus,
            "generator_gpu_type":      cfg._generator_gpu_type,
            "generator_instance_type": cfg.get_generator_instance_type(),
            "evaluator_vcpus":         cfg._evaluator_vcpus,
            "evaluator_gpu_type":      cfg._evaluator_gpu_type,
            "evaluator_instance_type": cfg.get_evaluator_instance_type(),
            "compute_units":           cfg.get_compute_units(),
            "storage_type":            cfg._storage_type,
            "storage_type_value":      cfg.get_storage_type(),
            "feasible":                feasible,
            "violation_score":         cfg.constraint_violations_score(),
            "max_requested_vcpus":     cfg.max_requested_vcpus(),
            "accuracy":                acc,
            "runtime":                 run,
            "cost":                    cost,
        })

    out_path = _DATA_DIR / "cloud_only_bo_samples.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Configurations written to {out_path}")

    individuals = [
        Individual(config=cfg, accuracy=acc, runtime=run, cost=cost)
        for cfg, acc, run, cost in observations
    ]
    pareto_front = _compute_pareto_front(individuals)
    print(f"Pareto front size: {len(pareto_front)}")
    write_pareto_front_to_csv(pareto_front)


if __name__ == "__main__":
    extract_bo_samples(n_samples=95, n_init=45, seed=62092)
