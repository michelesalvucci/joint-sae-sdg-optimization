"""Permutation importance analysis for the SAE surrogate model."""
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_regression

sys.path.append(str(Path(__file__).resolve().parent.parent / "sae"))
sys.path.append(str(Path(__file__).resolve().parent.parent))

from entity.configuration_set import ConfigurationSet, KEYS
from entity.configuration_set_aws import ConfigurationSetAWS
from sae.generation_manager import Individual
from sae.surrogate_models import SurrogateModel

# One name per raw decision variable (9 total)
RAW_FEATURE_NAMES = [
    "steps", "resolution", "scheduler",
    "gen_vcpus", "gen_gpu_type", "eval_vcpus", "eval_gpu_type",
    "compute", "storage", "num_images",
]


def _individual_to_raw(ind: Individual) -> np.ndarray:
    """Return a 9-element integer-index vector for one individual."""
    cfg = ind.config
    cls = type(cfg)
    return np.array([
        float(cls._num_inference_steps_values.index(cfg.get_num_inference_steps())),
        float(cls._resolution_values.index(cfg.get_resolution())),
        float(cfg._scheduler),                                           # already 0-3
        float(cls._generator_vcpus_values.index(cfg._generator_vcpus)), # vcpus index
        float(cfg._generator_gpu_type),                                  # already 0-3
        float(cls._evaluator_vcpus_values.index(cfg._evaluator_vcpus)), # vcpus index
        float(cfg._evaluator_gpu_type),                                  # already 0-3
        float(cls._compute_values.index(cfg.get_compute_units())),
        float(cfg._storage_type),                                        # already 0-3
        float(cls._num_generated_images_values.index(cfg.get_num_generated_images())),
    ])



def _data_importance(
    X_raw: np.ndarray,
    y: np.ndarray,
    n_repeats: int = 30,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Model-free feature importance via mutual information with bootstrap variance.

    Returns (means, stds) arrays of length n_features.
    The baseline MI is estimated once on the full data; variance is obtained
    by repeating the estimation on bootstrap resamples.
    """
    rng = np.random.default_rng(random_state)
    n = len(y)
    mi_baseline = mutual_info_regression(X_raw, y, random_state=random_state)
    mi_boot = np.zeros((n_repeats, X_raw.shape[1]))
    for r in range(n_repeats):
        idx = rng.integers(n, size=n)
        mi_boot[r] = mutual_info_regression(X_raw[idx], y[idx], random_state=random_state)
    return mi_baseline, mi_boot.std(axis=0)


def load_individuals(csv_path: Path) -> list[Individual]:
    df = pd.read_csv(csv_path)
    individuals = []
    for _, row in df.iterrows():
        config = ConfigurationSetAWS(**{k: v for k, v in row.to_dict().items() if k in KEYS})
        if config.compute_feasibility() and pd.notna(row.get("accuracy")):
            individuals.append(Individual(
                config=config,
                accuracy=float(row["accuracy"]),
                runtime=float(row["runtime"]),
                cost=float(row["cost"]),
                accuracy_std=float(row.get("accuracy_std", 0.0)),
            ))
    return individuals


def _y_values(individuals: list, target: str) -> np.ndarray:
    """Return the target array, applying log1p for runtime/cost."""
    if target == "accuracy":
        return np.array([ind.accuracy for ind in individuals])
    if target == "runtime":
        return np.log1p(np.maximum(0.0, [ind.runtime for ind in individuals]))
    # cost
    return np.log1p(np.maximum(0.0, [ind.cost for ind in individuals]))


def _raw_to_config(raw: np.ndarray) -> ConfigurationSetAWS:
    """Reconstruct a ConfigurationSetAWS from an 11-element raw index vector."""
    return ConfigurationSetAWS(
        num_inference_steps=ConfigurationSetAWS._num_inference_steps_values[int(raw[0])],
        resolution=ConfigurationSetAWS._resolution_values[int(raw[1])],
        scheduler=int(raw[2]),
        generator_vcpus=ConfigurationSetAWS._generator_vcpus_values[int(raw[3])],
        generator_gpu_type=int(raw[4]),
        evaluator_vcpus=ConfigurationSetAWS._evaluator_vcpus_values[int(raw[5])],
        evaluator_gpu_type=int(raw[6]),
        compute_units=ConfigurationSetAWS._compute_values[int(raw[7])],
        storage_type=int(raw[8]),
        num_generated_images=ConfigurationSetAWS._num_generated_images_values[int(raw[9])],
    )


def _generate_random_feasible(
    n: int,
    fixed_num_images: int = 100,
    random_state: int = 42,
) -> list[ConfigurationSetAWS]:
    """Sample `n` feasible ConfigurationSetAWS instances at random.

    All features are varied uniformly over their discrete domains except
    ``num_generated_images``, which is fixed to ``fixed_num_images``.
    """
    rng = np.random.default_rng(random_state)
    num_images_idx = ConfigurationSetAWS._num_generated_images_values.index(fixed_num_images)

    # Upper bounds (exclusive) for each raw index dimension (num_images excluded)
    bounds = [
        len(ConfigurationSetAWS._num_inference_steps_values),  # steps
        len(ConfigurationSetAWS._resolution_values),            # resolution
        len(ConfigurationSetAWS._scheduler_values),             # scheduler
        len(ConfigurationSetAWS._generator_vcpus_values),       # gen_vcpus
        len(ConfigurationSetAWS._generator_gpu_type),           # gen_gpu_type
        len(ConfigurationSetAWS._evaluator_vcpus_values),       # eval_vcpus
        len(ConfigurationSetAWS._evaluator_gpu_type),           # eval_gpu_type
        len(ConfigurationSetAWS._compute_values),               # compute
        len(ConfigurationSetAWS._storage_type_values),          # storage
    ]

    configs: list[ConfigurationSetAWS] = []
    while len(configs) < n:
        raw = np.array(
            [float(rng.integers(b)) for b in bounds] + [float(num_images_idx)]
        )
        cfg = _raw_to_config(raw)
        if cfg.compute_feasibility():
            configs.append(cfg)
    return configs


def generate_records(
    individuals: list[Individual],
    n: int = 200,
    fixed_num_images: int = 100,
    random_state: int = 42,
    out_path: Path | None = None,
) -> pd.DataFrame:
    """Train the SurrogateModel on *individuals*, generate *n* random feasible
    configurations (num_images fixed to *fixed_num_images*), predict all three
    objectives, and return the result as a DataFrame (optionally saving to CSV).
    """
    surrogate = SurrogateModel(random_state=random_state)
    surrogate.initial_design(individuals)
    print(f"Surrogate trained on {len(individuals)} individuals.")

    configs = _generate_random_feasible(n, fixed_num_images=fixed_num_images, random_state=random_state)
    print(f"Generated {len(configs)} random feasible configurations (num_images={fixed_num_images}).")

    rows = []
    for cfg in configs:
        rows.append({
            "num_inference_steps": cfg.get_num_inference_steps(),
            "resolution": cfg.get_resolution(),
            "scheduler": cfg._scheduler,
            "num_generated_images": cfg.get_num_generated_images(),
            "generator_vcpus": cfg._generator_vcpus,
            "generator_gpu_type": cfg._generator_gpu_type,
            "evaluator_vcpus": cfg._evaluator_vcpus,
            "evaluator_gpu_type": cfg._evaluator_gpu_type,
            "compute_units": cfg.get_compute_units(),
            "storage_type": cfg._storage_type,
            "accuracy": surrogate.predict_accuracy(cfg),
            "runtime": surrogate.predict_runtime(cfg),
            "cost": surrogate.predict_cost(cfg),
        })

    df = pd.DataFrame(rows)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f"Saved: {out_path}")
    return df


def plot_pdp(
    individuals: list[Individual],
    target: str,
    random_state: int = 42,
    out_path: Path | None = None,
) -> None:
    """Partial Dependence Plot computed manually over the 9-dim raw feature space.

    For each feature the other features are marginalized by averaging surrogate
    predictions over all training points, fixing only the swept feature value.
    X-axes show actual domain values (steps, resolution, …), not encoded indices.
    """
    surrogate = SurrogateModel(random_state=random_state)
    surrogate.initial_design(individuals)

    X_raw = np.array([_individual_to_raw(ind) for ind in individuals])

    inst_names = list(ConfigurationSetAWS._INSTANCE_TYPE_STR_TO_IDX.keys())
    gpu_type_names = ["T4", "A10G", "L4", "L40S"]
    domains: list[list] = [
        list(range(len(ConfigurationSetAWS._num_inference_steps_values))),
        list(range(len(ConfigurationSetAWS._resolution_values))),
        list(range(len(ConfigurationSetAWS._scheduler_values))),
        list(range(len(ConfigurationSetAWS._generator_vcpus_values))),
        list(range(len(ConfigurationSetAWS._generator_gpu_type))),
        list(range(len(ConfigurationSetAWS._evaluator_vcpus_values))),
        list(range(len(ConfigurationSetAWS._evaluator_gpu_type))),
        list(range(len(ConfigurationSetAWS._compute_values))),
        list(range(len(ConfigurationSetAWS._storage_type_values))),
        list(range(len(ConfigurationSetAWS._num_generated_images_values))),
    ]
    tick_labels: list[list] = [
        ConfigurationSetAWS._num_inference_steps_values,
        ConfigurationSetAWS._resolution_values,
        ["Euler", "DDIM", "DPM", "UNIPC"],
        ConfigurationSetAWS._generator_vcpus_values,
        gpu_type_names,
        ConfigurationSetAWS._evaluator_vcpus_values,
        gpu_type_names,
        ConfigurationSetAWS._compute_values,
        list(ConfigurationSetAWS._STORAGE_TYPE_STR_TO_IDX.keys()),
        ConfigurationSetAWS._num_generated_images_values,
    ]

    def _predict(cfg: ConfigurationSetAWS) -> float:
        if target == "accuracy":
            return surrogate.predict_accuracy(cfg)
        if target == "runtime":
            return surrogate.predict_runtime(cfg)
        return surrogate.predict_cost(cfg)

    n_features = len(RAW_FEATURE_NAMES)
    _PDP_SKIP = {}

    # Compute all PDP curves first so we can set a shared y-axis range.
    all_pdp: list[tuple[list, list, list, str]] = []
    for feat_idx in range(n_features):
        if RAW_FEATURE_NAMES[feat_idx] in _PDP_SKIP:
            continue
        vals = domains[feat_idx]
        pdp_means = []
        for v in vals:
            X_mod = X_raw.copy()
            X_mod[:, feat_idx] = float(v)
            mean_pred = float(np.mean([_predict(_raw_to_config(row)) for row in X_mod]))
            pdp_means.append(mean_pred)
        all_pdp.append((vals, pdp_means, tick_labels[feat_idx], RAW_FEATURE_NAMES[feat_idx]))

    all_means = [m for _, means, _, _ in all_pdp for m in means]
    y_min, y_max = min(all_means), max(all_means)
    y_margin = (y_max - y_min) * 0.05 or 0.01
    y_lim = (y_min - y_margin, y_max + y_margin)

    n_plots = len(all_pdp)
    ncols = 3
    nrows = (n_plots + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)

    for i, (vals, pdp_means, labels, fname) in enumerate(all_pdp):
        ax = axes.ravel()[i]
        xs = list(range(len(vals)))
        ax.plot(xs, pdp_means, marker="o")
        ax.set_xticks(xs)
        ax.set_xticklabels([str(l) for l in labels], rotation=30, ha="right", fontsize=8)
        ax.set_title(fname)
        ax.set_ylabel(target)
        ax.set_ylim(y_lim)

    for ax in axes.ravel()[n_plots:]:
        ax.set_visible(False)

    fig.suptitle(f"Partial Dependence Plot — {target}")
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_path}")
    else:
        plt.show()


def _plot_importance(
    means: np.ndarray,
    stds: np.ndarray,
    feature_names: list,
    xlabel: str,
    title: str,
    out_path: Path,
) -> None:
    """Render and save a horizontal bar chart of feature importances."""
    order  = np.argsort(means)
    means  = means[order]
    stds   = stds[order]
    colors = ["tab:red" if (m <= 0 or m <= s) else "tab:blue" for m, s in zip(means, stds)]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(
        np.array(feature_names)[order],
        means,
        xerr=stds,
        align="center",
        capsize=3,
        color=colors,
    )
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main(csv_path: Path, target: str, random_state: int, generate: bool = False, pdp: bool = False) -> None:
    individuals = load_individuals(csv_path)
    print(f"Loaded {len(individuals)} feasible individuals with known objectives.")

    out_dir = Path(__file__).resolve().parent.parent.parent / "logs" / "analysis"

    if pdp:
        plot_pdp(
            individuals,
            target,
            random_state=random_state,
            out_path=out_dir / f"pdp_{target}.png",
        )
        return

    if generate:
        generate_records(
            individuals,
            n=200,
            fixed_num_images=100,
            random_state=random_state,
            out_path=out_dir / "generated_records.csv",
        )
        return

    # For accuracy only model-quality features are considered; runtime/cost use all.
    ACCURACY_FEATURES = ["steps", "resolution", "scheduler"]
    feature_names = ACCURACY_FEATURES if target == "accuracy" else RAW_FEATURE_NAMES
    feature_indices = (
        [RAW_FEATURE_NAMES.index(f) for f in ACCURACY_FEATURES]
        if target == "accuracy"
        else list(range(len(RAW_FEATURE_NAMES)))
    )

    X_raw_all = np.array([_individual_to_raw(ind) for ind in individuals])
    X_raw = X_raw_all[:, feature_indices]
    y = _y_values(individuals, target)

    means, stds = _data_importance(X_raw, y, n_repeats=30, random_state=random_state)

    _plot_importance(
        means, stds,
        feature_names=feature_names,
        xlabel="Mutual information (nats)",
        title=f"Feature importance — {target}",
        out_path=out_dir / f"permutation_importance_{target}.png",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Permutation importance for the SAE surrogate.")
    parser.add_argument("--csv", type=Path,
                        default=Path(__file__).resolve().parent.parent.parent / "data" / "lhs_samples-tmp.csv",
                        metavar="CSV")
    parser.add_argument("--target", choices=["accuracy", "runtime", "cost"], default="accuracy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--generate", action="store_true",
                        help="Train surrogate on the CSV data and generate 200 random records (num_images=100 fixed).")
    parser.add_argument("--pdp", action="store_true",
                        help="Plot Partial Dependence Plot using the surrogate model's Random Forest.")
    args = parser.parse_args()
    main(args.csv, args.target, args.seed, generate=args.generate, pdp=args.pdp)


"""
python src/analysis/permutation_importance.py
python src/analysis/permutation_importance.py --target runtime
python src/analysis/permutation_importance.py --target cost
python src/analysis/permutation_importance.py --csv data/lhs_samples.csv --target accuracy
python src/analysis/permutation_importance.py --generate
python src/analysis/permutation_importance.py --csv data/lhs_samples.csv --generate
python src/analysis/permutation_importance.py --pdp
python src/analysis/permutation_importance.py --pdp --target runtime
python src/analysis/permutation_importance.py --pdp --target cost
"""