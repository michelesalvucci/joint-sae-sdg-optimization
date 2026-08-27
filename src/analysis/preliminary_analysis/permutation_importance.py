"""Permutation importance analysis for the three SAE objectives using Random Forests."""
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from preliminary_aws_sdg_configuration_set import PreliminaryAwsSdgConfigurationSet

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from sae.generation_manager.generation_manager import Individual

RAW_FEATURE_NAMES = [
    "steps", "resolution", "scheduler",
    "generator_instance_type", "evaluator_instance_type",
    "compute", "storage", "num_generated_images",
]


K = 100  # number of trees


def _individual_to_raw(ind: Individual) -> np.ndarray:
    """Return a 10-element integer-index vector for one individual."""
    cfg = ind.config
    cls = type(cfg)
    return np.array([
        float(cls.get_dimensions()["num_inference_steps"].index(cfg.get_num_inference_steps())),
        float(cls.get_dimensions()["resolution"].index(cfg.get_resolution())),
        float(cls.get_dimensions()["scheduler"].index(cfg._scheduler)),
        float(cfg._generator_gpu_type),
        float(cfg._evaluator_gpu_type),
        float(cls.get_dimensions()["compute_units"].index(cfg.get_compute_units())),
        float(cfg._storage_type),
        float(cls.get_dimensions()["num_generated_images"].index(cfg.get_num_generated_images())),
    ])


def load_individuals(csv_path: Path) -> list[Individual]:
    df = pd.read_csv(csv_path)
    individuals = []
    for _, row in df.iterrows():
        config = PreliminaryAwsSdgConfigurationSet(**{k: v for k, v in row.to_dict().items() if k in PreliminaryAwsSdgConfigurationSet.get_dimensions().keys()})
        if config.compute_feasibility() and pd.notna(row.get("accuracy")):
            individuals.append(Individual(
                config=config,
                accuracy=float(row["accuracy"]),
                runtime=float(row["runtime"]),
                cost=float(row["cost"])
            ))
    return individuals


def _plot_std_importance(importances: np.ndarray, feature_names: list, title: str, out_path: Path) -> None:
    order = importances.argsort()[::-1]
    names = [feature_names[i] for i in order]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(
        names[::-1],
        importances[order][::-1],
        align="center",
    )
    ax.set_xlabel("Mean decrease in impurity (MDI)")
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def _plot_importance(result, feature_names: list, title: str, out_path: Path) -> None:
    order = result.importances_mean.argsort()[::-1]
    means = result.importances_mean[order]
    stds = result.importances_std[order]
    names = [feature_names[i] for i in order]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(
        names[::-1],
        means[::-1],
        xerr=stds[::-1],
        align="center",
        capsize=3,
    )
    ax.set_xlabel("Permutation importance (mean decrease in R²)")
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main(csv_path: Path, random_state: int) -> None:
    individuals = load_individuals(csv_path)
    print(f"Loaded {len(individuals)} feasible individuals with known objectives.")

    X = np.array([_individual_to_raw(ind) for ind in individuals])
    y_acc  = np.array([ind.accuracy for ind in individuals])
    y_run  = np.log1p(np.maximum(0.0, [ind.runtime for ind in individuals]))
    y_cost = np.log1p(np.maximum(0.0, [ind.cost    for ind in individuals]))

    X_train, X_val, y_acc_tr, y_acc_val, y_run_tr, y_run_val, y_cost_tr, y_cost_val = (
        train_test_split(X, y_acc, y_run, y_cost, test_size=0.3, random_state=random_state)
    )
    print(f"Train: {len(X_train)}   Val: {len(X_val)}")

    out_dir = Path(__file__).resolve().parent.parent.parent.parent / "logs" / "analysis"

    for target, y_tr, y_val, label in [
        ("accuracy", y_acc_tr,  y_acc_val,  "Accuracy"),
        ("runtime",  y_run_tr,  y_run_val,  "Runtime (log1p)"),
        ("cost",     y_cost_tr, y_cost_val, "Cost (log1p)"),
    ]:
        print(f"\n--- {label} ---")
        rf = RandomForestRegressor(n_estimators=K, random_state=random_state)
        rf.fit(X_train, y_tr)

        std_imp = rf.feature_importances_
        print("  Standard (MDI) feature importances:")
        for i in std_imp.argsort()[::-1]:
            print(f"  {RAW_FEATURE_NAMES[i]:<20}{std_imp[i]:.3f}")

        _plot_std_importance(
            std_imp,
            RAW_FEATURE_NAMES,
            title=f"Standard Importance (MDI) — {label}",
            out_path=out_dir / f"standard_importance_{target}.png",
        )

        r = permutation_importance(rf, X_val, y_val, n_repeats=30, random_state=random_state)

        print("  Permutation feature importances:")
        for i in r.importances_mean.argsort()[::-1]:
            if r.importances_mean[i] - 2 * r.importances_std[i] > 0:
                print(f"  {RAW_FEATURE_NAMES[i]:<20}"
                      f"{r.importances_mean[i]:.3f}"
                      f" +/- {r.importances_std[i]:.3f}")

        _plot_importance(
            r,
            RAW_FEATURE_NAMES,
            title=f"Permutation Importance — {label}",
            out_path=out_dir / f"permutation_importance_{target}.png",
        )

        if target == "accuracy":
            _plot_importance_by_resolution(
                rf, X_val, y_acc_val, RAW_FEATURE_NAMES, random_state,
                out_path=out_dir / "permutation_importance_accuracy_by_resolution.png",
            )


def _plot_importance_by_resolution(
    rf, X_val: np.ndarray, y_val: np.ndarray,
    feature_names: list, random_state: int, out_path: Path,
) -> None:
    RES_IDX = feature_names.index("resolution")
    res_indices = sorted(set(X_val[:, RES_IDX].astype(int)))
    res_labels = [str(PreliminaryAwsSdgConfigurationSet.get_dimensions()["resolution"][i]) for i in res_indices]

    res_results = []
    for res_idx_val in res_indices:
        mask = X_val[:, RES_IDX].astype(int) == res_idx_val
        if mask.sum() < 5:
            res_results.append(None)
            continue
        r = permutation_importance(rf, X_val[mask], y_val[mask], n_repeats=30, random_state=random_state)
        res_results.append(r)

    valid = [r for r in res_results if r is not None]
    x_max = max(r.importances_mean.max() for r in valid) if valid else 1.0
    x_min = min(r.importances_mean.min() for r in valid) if valid else 0.0
    x_margin = max((x_max - x_min) * 0.05, 0.02)

    n_res = len(res_indices)
    ncols = min(n_res, 3)
    nrows = (n_res + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows), squeeze=False)
    feat_arr = np.array(feature_names)

    for plot_i, (res_label, r) in enumerate(zip(res_labels, res_results)):
        ax = axes.ravel()[plot_i]
        if r is None:
            ax.set_title(f"res={res_label} (too few samples)")
            ax.axis("off")
            continue
        order = r.importances_mean.argsort()
        ax.barh(
            feat_arr[order],
            r.importances_mean[order],
            xerr=r.importances_std[order],
            align="center",
            capsize=3,
        )
        ax.set_xlabel("Permutation importance (mean decrease in R²)")
        ax.set_title(f"Accuracy — resolution={res_label}")
        ax.set_xlim(x_min - x_margin, x_max + x_margin)

    for ax in axes.ravel()[n_res:]:
        ax.set_visible(False)

    fig.suptitle("Permutation Importance — Accuracy (by resolution)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    """
    python src/analysis/permutation_importance.py
    python src/analysis/permutation_importance.py --csv data/lhs_samples.csv
    python src/analysis/permutation_importance.py --csv data/lhs_samples.csv --seed 0
    """
    parser = argparse.ArgumentParser(description="Permutation importance for the SAE surrogate.")
    parser.add_argument("--csv", type=Path,
                        default=Path(__file__).resolve().parent.parent.parent.parent / "results" / "R1" / "lhs_samples.csv",
                        metavar="CSV")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.csv, args.seed)
