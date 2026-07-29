import sys
from pathlib import Path

import pandas as pd
import pygmo as pg

# sys.path.append(str(Path(__file__).resolve().parent.parent))
# from sae.generation_manager import Individual

from pymoo.indicators.hv import HV

import numpy as np
from common import normalize_front, load_front, RESULTS_PATH


# Joint-optimization Pareto front
joint_front = load_front(
    RESULTS_PATH / "R2_95" / "final_pareto_front.csv"
)
normalized_joint_front = normalize_front(joint_front)
print("Normalized Joint Front:", normalized_joint_front)

# Model-optimization Pareto front
model_front = load_front(
    RESULTS_PATH / "B1" / "final_pareto_front_b1.csv"
)
normalized_model_front = normalize_front(model_front)

# Cloud-optimization Pareto front
cloud_front = load_front(
    RESULTS_PATH / "B2" / "final_pareto_front_b2.csv"
)
normalized_cloud_front = normalize_front(cloud_front)

# Practitioner baseline Pareto front
practitioner_front = load_front(
    RESULTS_PATH / "practitioner_baseline_aws" / "efs-based" / "final_pareto_front_pb.csv"
)
normalized_practitioner_front = normalize_front(practitioner_front)

# Initialize and compute HV indicator for each front
ind_hv = HV(ref_point=np.array([0.000, 1.000, 1.000]))

print("Hypervolume Joint:", round(ind_hv(normalized_joint_front), 3))

print("Hypervolume Model:", round(ind_hv(normalized_model_front), 3))

print("Hypervolume Cloud:", round(ind_hv(normalized_cloud_front), 3))

print("Hypervolume Practitioner:", round(ind_hv(normalized_practitioner_front), 3))


# def read_pareto_front(csv_path: str | Path) -> list[Individual]:
#     df = pd.read_csv(csv_path)#.rename(columns={"accuracy2": "accuracy", "runtime2": "runtime", "cost2": "cost"})
#     return [
#         Individual(config=None, accuracy=row.accuracy, runtime=row.runtime, cost=row.cost)
#         for row in df.itertuples(index=False)
#     ]


# # Ideal (best possible) values for each objective.
# IDEAL_ACCURACY = 0.467
# IDEAL_RUNTIME  = 728.52
# IDEAL_COST     = 0.2260


# def hypervolume(pareto_front: list[Individual], reference_point: tuple[float, float, float]) -> float:
#     """
#     Normalised 3-D hypervolume computed via pygmo.

#     Objectives are mapped to [0, 1] using fixed ideal values and the
#     caller-supplied *reference_point* as the nadir anchor, then all
#     objectives are expressed as minimisation problems:

#     * accuracy  (maximised): norm = (acc − worst) / (ideal − worst), negated
#     * runtime   (minimised): norm = (rt  − ideal) / (worst − ideal)
#     * cost      (minimised): norm = (c   − ideal) / (worst − ideal)

#     The HV reference point in normalised space is (0, 1, 1).
#     """
#     if not pareto_front:
#         return 0.0

#     worst_acc, worst_runtime, worst_cost = reference_point

#     points = [
#         (
#             -((ind.accuracy - worst_acc)     / (IDEAL_ACCURACY - worst_acc)),
#              (ind.runtime   - IDEAL_RUNTIME) / (worst_runtime  - IDEAL_RUNTIME),
#              (ind.cost      - IDEAL_COST)    / (worst_cost     - IDEAL_COST),
#         )
#         for ind in pareto_front
#     ]

#     return pg.hypervolume(points).compute([0.0, 1.0, 1.0])


# if __name__ == "__main__":
#     file_path = Path(__file__).parent.parent.parent / "logs" / "final_results" / "final_pareto_front.csv"
#     front = read_pareto_front(file_path)
#     worst_point = (0.2110, 8852.77, 9.3070)
#     hv = hypervolume(front, worst_point)
#     print(f"Pareto front size : {len(front)}")
#     print(f"Hypervolume       : {hv:.3f}")
