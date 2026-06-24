import math
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")   # non-interactive backend; works without a display
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker



# ── colour palette (accessible, colour-blind-friendly) ───────────────────────
_C_ACC  = "#1f77b4"   # blue
_C_RUN  = "#ff7f0e"   # orange
_C_COST = "#2ca02c"   # green


# ── helpers ───────────────────────────────────────────────────────────────────

def _unzip_stats(series: list[tuple[float, float, float]]) -> tuple[list[float], list[float], list[float]]:
    """Split a list of (min, mean, max) tuples into three flat lists."""
    mins   = [t[0] for t in series]
    means  = [t[1] for t in series]
    maxs   = [t[2] for t in series]
    return mins, means, maxs


def _savefig(fig: "plt.Figure", path: Path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  → saved {path}")


# ── Chart 1: RMSE ─────────────────────────────────────────────────────────────

def plot_rmse(tracking: dict, out_dir: str | Path = "logs", tag: str = "") -> Path:
    fe        = tracking["fe"]
    rmse_acc  = tracking["rmse_acc"]
    rmse_run  = tracking["rmse_run"]
    rmse_cost = tracking.get("rmse_cost", [])

    series = [
        (rmse_acc,  "RMSE accuracy", _C_ACC,  "o"),
        (rmse_run,  "RMSE runtime",  _C_RUN,  "s"),
        (rmse_cost, "RMSE cost",     _C_COST, "^"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)

    for ax, (values, label, colour, marker) in zip(axes, series):
        if values:
            ax.plot(fe, values, color=colour, marker=marker, markersize=3,
                    linewidth=1.5)
            ax.set_ylim(min(values), max(values))
        ax.set_xlabel("Function evaluations (fe)", fontsize=10)
        ax.set_ylabel("RMSE", fontsize=10)
        ax.set_title(label, fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.yaxis.set_minor_locator(mticker.AutoMinorLocator())

    fig.suptitle("Surrogate RMSE over time", fontsize=13, y=1.02)
    fig.tight_layout()

    fname = f"rmse_{tag}.png" if tag else "rmse.png"
    path  = Path(out_dir) / fname
    _savefig(fig, path)
    plt.close(fig)
    return path


# ── Chart 2: Objectives ───────────────────────────────────────────────────────

def plot_objectives(tracking: dict, out_dir: str | Path = "logs") -> Path:
    """
    Plot accuracy, runtime and cost (min/mean/max) for both the
    population and the archive vs. fe.

    Returns the path of the saved PNG file.
    """
    # (where fe stays constant) are still plotted as distinct points.
    fe  = tracking["fe"]
    gen = tracking.get("gen", list(range(len(fe))))

    obj_keys = [
        ("pop_acc",  "arc_acc",  "pf_acc",  "cand_acc",  "Accuracy (↑)",        _C_ACC,  "bar_A"),
        ("pop_run",  "arc_run",  "pf_run",  "cand_run",  "Runtime  [s] (↓)",    _C_RUN,  "bar_T"),
        ("pop_cost", "arc_cost", "pf_cost", "cand_cost", "Cost  [$] (↓)",       _C_COST, "bar_C"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)

    for ax, (pop_key, arc_key, pf_key, cand_key, ylabel, colour, constraint_key) in zip(axes, obj_keys):
        if tracking.get(pop_key) and tracking.get(arc_key) and tracking.get(pf_key):
            pmins, pmeans, pmaxs = _unzip_stats(tracking[pop_key])
            amins, ameans, amaxs = _unzip_stats(tracking[arc_key])
            pfmins, pfmeans, pfmaxs = _unzip_stats(tracking[pf_key])

            # Population: filled band + mean line
            # ax.fill_between(gen, pmins, pmaxs, alpha=0.15, color=colour)
            ax.plot(gen, pmeans, color=colour, linewidth=1.8, linestyle="--", label="Pop mean")
            # Archive: filled band + mean line (darker)
            # ax.fill_between(gen, amins, amaxs, alpha=0.25, color=colour)
            # ax.plot(gen, ameans, color=colour, linewidth=2.2, label="Archive mean")
            # Pareto front: filled band + mean line (darker)
            # ax.fill_between(gen, pfmins, pfmaxs, alpha=0.15, color=colour)
            ax.plot(gen, pfmeans, color=colour, linewidth=2.2, label="Pareto front mean")

        # Real-evaluated candidates: mean only, skipping NaN entries
        cand_series = tracking.get(cand_key, [])
        if cand_series:
            _, cmeans, _ = _unzip_stats(cand_series)
            # cand_* is only populated during GA (starts at gen 1)
            cand_gen = gen[1:] if len(cand_series) == len(gen) - 1 else gen[:len(cand_series)]
            # Filter out NaN positions
            valid_gen   = [g for g, m in zip(cand_gen, cmeans) if not (isinstance(m, float) and math.isnan(m))]
            valid_means = [m for m in cmeans if not (isinstance(m, float) and math.isnan(m))]
            if valid_gen:
                ax.plot(valid_gen, valid_means, color=colour, linewidth=1.8, linestyle=":",
                        marker="o", markersize=4, zorder=5, label="Candidates (real-eval) mean")

        ax.set_xlabel("Generation", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(ylabel, fontsize=11)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        ax.grid(True, linestyle="--", alpha=0.4)

        constraint_val = tracking.get(constraint_key)
        if constraint_val is not None:
            ax.axhline(constraint_val, color="red", linewidth=1.5, linestyle="--",
                       label=f"Constraint ({constraint_key}={constraint_val})", zorder=6)

        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), fontsize=9)

    fig.suptitle("Objective statistics over time", fontsize=14, y=1.01)
    fig.tight_layout()

    fname = f"objectives.png"
    path  = Path(out_dir) / fname
    _savefig(fig, path)
    plt.close(fig)
    return path


# ── Chart 4: Real-run costs ──────────────────────────────────────────────────

def plot_real_run_costs(tracking: dict, out_dir: str | Path = "logs") -> Path:
    """
    Plot the cost of each real-eval batch (bar chart) and the cumulative
    cost (line chart) over the GA phase.

    Returns the path of the saved PNG file.
    """
    batch_cost = tracking.get("batch_cost", [])
    cumulative = tracking.get("cumulative_cost", [])
    # Use the fe values recorded during the GA phase (skip the initial point)
    fe_values  = tracking["fe"][1:]  # first entry is initial design

    # Align lengths in case of any mismatch
    n = min(len(batch_cost), len(cumulative), len(fe_values))
    if n == 0:
        return Path(out_dir) / "real_run_costs.png"

    fe_vals   = fe_values[:n]
    batch_c   = batch_cost[:n]
    cumul_c   = cumulative[:n]

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()

    bar_width = max(1, (fe_vals[-1] - fe_vals[0]) / (len(fe_vals) + 1) * 0.6) if len(fe_vals) > 1 else 1
    ax1.bar(fe_vals, batch_c, width=bar_width, color=_C_COST, alpha=0.6, label="Batch cost ($)")
    ax2.plot(fe_vals, cumul_c, color=_C_RUN, linewidth=2.2, marker="o",
             markersize=4, label="Cumulative cost ($)")

    ax1.set_xlabel("Function evaluations (fe)", fontsize=11)
    ax1.set_ylabel("Batch cost ($)", fontsize=11, color=_C_COST)
    ax2.set_ylabel("Cumulative cost ($)", fontsize=11, color=_C_RUN)
    ax1.tick_params(axis="y", labelcolor=_C_COST)
    ax2.tick_params(axis="y", labelcolor=_C_RUN)

    ax1.set_title("Real-run cost per batch and cumulative cost (GA phase)", fontsize=13)
    ax1.grid(True, linestyle="--", alpha=0.4)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=10, loc="upper left")
    fig.tight_layout()

    fname = "real_run_costs.png"
    path  = Path(out_dir) / fname
    _savefig(fig, path)
    plt.close(fig)
    return path


# ── Chart 5: Parameter distributions among top-N individuals ─────────────────

def plot_parameter_distributions(individuals: "Sequence", out_dir: str | Path = "logs") -> Path:
    from entity.configuration_set import ConfigurationSet
    from entity.configuration_set_aws import ConfigurationSetAWS

    sorted_inds = sorted(
        individuals,
        key=lambda ind: (-float(ind.accuracy), float(ind.runtime), float(ind.cost)),
    )
    top = sorted_inds

    if not top:
        return Path(out_dir) / "param_distributions.png"

    # ── parameter definitions (label, ordered possible values, extractor) ────
    param_specs: list[tuple[str, list, callable]] = [
        (
            "Inference Steps",
            ConfigurationSet._num_inference_steps_values,
            lambda ind: ind.config.get_num_inference_steps(),
        ),
        (
            "Num Generated Images",
            ConfigurationSet._num_generated_images_values,
            lambda ind: ind.config.get_num_generated_images(),
        ),
        (
            "Resolution",
            ConfigurationSet._resolution_values,
            lambda ind: ind.config.get_resolution(),
        ),
        (
            "Scheduler",
            list(ConfigurationSet._SCHED_STR_TO_IDX.keys()),
            lambda ind: ind.config.get_scheduler(),
        ),
        (
            "Generator vCPUs",
            ConfigurationSet._generator_vcpus_values,
            lambda ind: ind.config._generator_vcpus,
        ),
        (
            "Generator GPU Type",
            list(ConfigurationSetAWS._GPU_TYPE_STR_TO_IDX.keys()),
            lambda ind: ind.config.get_generator_gpu_type(),
        ),
        (
            "Evaluator vCPUs",
            ConfigurationSet._evaluator_vcpus_values,
            lambda ind: ind.config._evaluator_vcpus,
        ),
        (
            "Evaluator GPU Type",
            list(ConfigurationSetAWS._GPU_TYPE_STR_TO_IDX.keys()),
            lambda ind: ind.config.get_evaluator_gpu_type(),
        ),
        (
            "Compute Units",
            ConfigurationSet._compute_values,
            lambda ind: ind.config.get_compute_units(),
        ),
        (
            "Storage Type",
            list(ConfigurationSetAWS._STORAGE_TYPE_STR_TO_IDX.keys()),
            lambda ind: ind.config.get_storage_type(),
        )
    ]

    # ── layout: 4 columns, as many rows as needed ─────────────────────────────
    n_params = len(param_specs)
    n_cols   = 4
    n_rows   = math.ceil(n_params / n_cols)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(5 * n_cols, 3.5 * n_rows),
    )
    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for ax, (label, possible_values, extractor) in zip(axes_flat, param_specs):
        # Count occurrences of each value
        counts: dict = {str(v): 0 for v in possible_values}
        for ind in top:
            val = str(extractor(ind))
            counts[val] = counts.get(val, 0) + 1

        x_labels = [str(v) for v in possible_values]
        y_values = [counts.get(lbl, 0) for lbl in x_labels]

        bars = ax.bar(range(len(x_labels)), y_values, color=_C_ACC, alpha=0.8, edgecolor="white")

        # Annotate each bar with its count (skip zeros to reduce clutter)
        for bar, yv in zip(bars, y_values):
            if yv > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.15,
                    str(yv),
                    ha="center", va="bottom", fontsize=8,
                )

        ax.set_xticks(range(len(x_labels)))
        ax.set_xticklabels(x_labels, rotation=35, ha="right", fontsize=8)
        ax.set_title(label, fontsize=10, pad=4)
        ax.set_ylabel("Count", fontsize=8)
        ax.set_ylim(0, len(top) + 1)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    # Hide any unused subplots
    for ax in axes_flat[n_params:]:
        ax.set_visible(False)

    fig.suptitle(
        f"Parameter value distribution – top {len(top)} individuals",
        fontsize=14, y=1.01,
    )
    fig.tight_layout()

    fname = "param_distributions.png"
    path  = Path(out_dir) / fname
    _savefig(fig, path)
    plt.close(fig)
    return path


def plot_constraint_violation(tracking: dict, out_dir: str | Path = "logs") -> Path:
    """
    Plot the mean constraint violation score across the population
    and the constraint-handling probability p_i at each generation.

    Returns the path of the saved PNG file.
    """
    pop_cv = tracking.get("pop_cv", [])
    p_i    = tracking.get("p_i", [])
    gen    = tracking.get("gen", list(range(len(pop_cv))))

    fname = "constraint_violation.png"
    path  = Path(out_dir) / fname

    if not pop_cv:
        return path

    n = min(len(pop_cv), len(gen))
    mins, means, maxs = _unzip_stats(pop_cv[:n])

    fig, ax1 = plt.subplots(figsize=(9, 4))

    ax1.plot(gen[1:n], means[1:], color=_C_ACC, marker="o", markersize=3,
             linewidth=1.5, label="Mean CV")
    ax1.set_xlabel("Generation", fontsize=11)
    ax1.set_ylabel("Mean constraint violation score", fontsize=11, color=_C_ACC)
    ax1.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax1.tick_params(axis="y", labelcolor=_C_ACC)
    ax1.grid(True, linestyle="--", alpha=0.4)

    if p_i:
        ax2 = ax1.twinx()
        np_i = min(len(p_i), len(gen))
        ax2.plot(gen[1:np_i], p_i[1:np_i], color=_C_RUN, marker="s", markersize=3,
                 linewidth=1.5, linestyle="--", label="$p_i$")
        ax2.set_ylabel("$p_i$", fontsize=11, color=_C_RUN)
        ax2.set_ylim(0.0, 1.0)
        ax2.tick_params(axis="y", labelcolor=_C_RUN)

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc="upper right")
    else:
        ax1.legend(fontsize=9)

    ax1.set_title("Population constraint violation and $p_i$ over time", fontsize=13)
    fig.tight_layout()

    _savefig(fig, path)
    plt.close(fig)
    return path


# ── Chart 6: Candidates per generation ──────────────────────────────────────

def plot_candidate_counts(tracking: dict, out_dir: str | Path = "logs") -> Path:
    """
    Bar chart of how many real-evaluated candidates were selected each generation.

    Returns the path of the saved PNG file.
    """
    cand_count = tracking.get("cand_count", [])
    fname = "candidate_counts.png"
    path  = Path(out_dir) / fname

    if not cand_count:
        return path

    # cand_count is aligned with gen[1:] (GA phase starts at gen 1)
    gen = tracking.get("gen", list(range(len(cand_count) + 1)))
    cand_gen = gen[1:] if len(cand_count) == len(gen) - 1 else gen[:len(cand_count)]

    n = min(len(cand_count), len(cand_gen))
    gen_vals   = cand_gen[:n]
    count_vals = cand_count[:n]

    fig, ax = plt.subplots(figsize=(10, 4))
    bar_width = max(0.6, 0.6) if n == 1 else 0.6
    bars = ax.bar(gen_vals, count_vals, width=bar_width, color=_C_ACC, alpha=0.75, edgecolor="white")

    # Annotate non-zero bars
    for bar, cv in zip(bars, count_vals):
        if cv > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.1,
                str(cv),
                ha="center", va="bottom", fontsize=8,
            )

    ax.set_xlabel("Generation", fontsize=11)
    ax.set_ylabel("# Candidates (real-eval)", fontsize=11)
    ax.set_title("Number of real-evaluated candidates per generation", fontsize=13)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()

    _savefig(fig, path)
    plt.close(fig)
    return path


# ── Convenience wrapper ───────────────────────────────────────────────────────

def plot_all(tracking: dict, out_dir: str | Path = "logs") -> list[Path]:
    """
    Generate all three charts and return their paths.
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    paths = [
        plot_rmse(tracking,              out_dir=out_dir),
        plot_objectives(tracking,        out_dir=out_dir),
        plot_real_run_costs(tracking,    out_dir=out_dir),
        plot_constraint_violation(tracking, out_dir=out_dir),
        plot_candidate_counts(tracking,  out_dir=out_dir),
    ]
    print(f"Plots saved ({len(paths)} files).")
    return paths
