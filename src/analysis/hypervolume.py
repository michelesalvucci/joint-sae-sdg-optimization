import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from sae.generation_manager import Individual


def read_pareto_front(csv_path: str | Path) -> list[Individual]:

    df = pd.read_csv(csv_path, usecols=["accuracy", "runtime", "cost"])
    return [
        Individual(config=None, accuracy=row.accuracy, runtime=row.runtime, cost=row.cost)
        for row in df.itertuples(index=False)
    ]


# Ideal (best possible) values for each objective.
IDEAL_ACCURACY = 0.373
IDEAL_RUNTIME  = 30.0
IDEAL_COST     = 0.01


def hypervolume(pareto_front: list[Individual], reference_point: tuple[float, float, float]) -> float:
    """
    Normalised 3-D hypervolume.

    Each objective is mapped to [0, 1] using fixed ideal values and the
    caller-supplied *reference_point* as the worst (nadir) anchor:

    * accuracy  (maximised): norm = (acc − worst) / (ideal − worst)  → 1 is best
    * runtime   (minimised): norm = (rt  − ideal) / (worst − ideal)  → 0 is best
    * cost      (minimised): norm = (c   − ideal) / (worst − ideal)  → 0 is best

    After normalisation, accuracy is negated so that all objectives are
    minimised; the HV reference point in the normalised space is (0, 1, 1).

    Args:
        pareto_front:    List of non-dominated individuals.
        reference_point: ``(worst_accuracy, worst_runtime, worst_cost)`` nadir point.

    Returns:
        Normalised hypervolume in [0, 1]³ (float ≥ 0).
    """
    if not pareto_front:
        return 0.0

    worst_acc, worst_runtime, worst_cost = reference_point

    def _norm(ind: Individual) -> tuple[float, float, float]:
        n_acc     = (ind.accuracy - worst_acc)     / (IDEAL_ACCURACY - worst_acc)
        n_runtime = (ind.runtime  - IDEAL_RUNTIME) / (worst_runtime  - IDEAL_RUNTIME)
        n_cost    = (ind.cost     - IDEAL_COST)    / (worst_cost     - IDEAL_COST)
        return (-n_acc, n_runtime, n_cost)

    points = [_norm(ind) for ind in pareto_front]

    # In normalised space the worst point (HV reference) is (0, 1, 1)
    # for (−norm_acc, norm_runtime, norm_cost).
    ref_min = (0.0, 1.0, 1.0)

    return _hv3d(points, ref_min)


def _hv2d(points: list[tuple[float, float]], ref: tuple[float, float]) -> float:
    """
    Exact 2-D hypervolume for minimisation.

    Filters dominated points, sorts by the first objective, then sums
    the areas of the staircase strips up to *ref*.

    Args:
        points: List of ``(x, y)`` pairs.
        ref:    ``(ref_x, ref_y)`` reference point; must dominate all points.

    Returns:
        2-D hypervolume (float ≥ 0).
    """
    if not points:
        return 0.0

    # Build the 2-D Pareto front: sort by x ascending, keep only points
    # where y strictly improves (decreases).
    sorted_pts = sorted(points, key=lambda p: p[0])
    front: list[tuple[float, float]] = []
    min_y = float("inf")
    for p in sorted_pts:
        if p[1] < min_y:
            front.append(p)
            min_y = p[1]

    # Staircase area: for each point i, width = x_{i+1} − x_i, height = ref_y − y_i.
    hv = 0.0
    for i, (x_i, y_i) in enumerate(front):
        x_next = front[i + 1][0] if i + 1 < len(front) else ref[0]
        hv += (x_next - x_i) * (ref[1] - y_i)
    return hv


def _hv3d(points: list[tuple[float, float, float]], ref: tuple[float, float, float]) -> float:
    """
    Exact 3-D hypervolume for minimisation via the sweep-line algorithm.

    Sort by the third objective (z) ascending, then integrate the 2-D
    hypervolume over consecutive slabs in the z dimension.

    Args:
        points: List of ``(x, y, z)`` triples.
        ref:    ``(ref_x, ref_y, ref_z)`` reference point.

    Returns:
        3-D hypervolume (float ≥ 0).
    """
    if not points:
        return 0.0

    sorted_pts = sorted(points, key=lambda p: p[2])

    hv = 0.0
    for i, pt in enumerate(sorted_pts):
        z_next = sorted_pts[i + 1][2] if i + 1 < len(sorted_pts) else ref[2]
        slab_height = z_next - pt[2]
        if slab_height <= 0:
            continue
        # Points 0 … i are active in the slab [pt.z, z_next].
        xy_points = [(p[0], p[1]) for p in sorted_pts[: i + 1]]
        hv += slab_height * _hv2d(xy_points, (ref[0], ref[1]))

    return hv


if __name__ == "__main__":
    file_path = Path(__file__).parent.parent.parent / "logs" / "final_results" / "final_pareto_front.csv"
    front = read_pareto_front(file_path)
    worst_point = (0.1553003621236107, 19359.053065228, 28.08277893452664)
    hv = hypervolume(front, worst_point)
    print(f"Pareto front size : {len(front)}")
    print(f"Hypervolume       : {hv:.6f}")
