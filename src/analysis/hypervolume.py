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


def hypervolume(pareto_front: list[Individual], reference_point: tuple[float, float, float],) -> float:
    if not pareto_front:
        return 0.0

    ref_acc, ref_runtime, ref_cost = reference_point

    # Convert to a uniform minimisation problem: negate accuracy.
    points: list[tuple[float, float, float]] = [
        (-ind.accuracy, ind.runtime, ind.cost)
        for ind in pareto_front
    ]
    ref_min = (-ref_acc, ref_runtime, ref_cost)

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
    ref = (0.1553003621236107, 19359.053065228, 28.08277893452664)
    hv = hypervolume(front, ref)
    print(f"Pareto front size : {len(front)}")
    print(f"Hypervolume       : {hv:.6f}")
