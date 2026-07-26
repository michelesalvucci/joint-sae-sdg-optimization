from pymoo.indicators.igd import IGD
from pymoo.indicators.igd_plus import IGDPlus

import numpy as np
from common import normalize_front, load_front, RESULTS_PATH

# Load reference front (all the non-dominated solutions across the baselines)
reference_front = load_front(
    RESULTS_PATH / "reference-front.csv"
)
normalized_reference_front = normalize_front(reference_front)

# Joint-optimization Pareto front
joint_front = load_front(
    RESULTS_PATH / "R2" / "final_pareto_front.csv"
)
normalized_joint_front = normalize_front(joint_front)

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


# Initialize and compute IGD and IGD+ indicators for each front
ind_igd = IGD(normalized_reference_front)
ind_igd_plus = IGDPlus(normalized_reference_front)

print("IGD Joint:", round(ind_igd(normalized_joint_front), 3))
print("IGD+ Joint:", round(ind_igd_plus(normalized_joint_front), 3))

print("IGD Model:", round(ind_igd(normalized_model_front), 3))
print("IGD+ Model:", round(ind_igd_plus(normalized_model_front), 3))

print("IGD Cloud:", round(ind_igd(normalized_cloud_front), 3))
print("IGD+ Cloud:", round(ind_igd_plus(normalized_cloud_front), 3))

print("IGD Practitioner:", round(ind_igd(normalized_practitioner_front), 3))
print("IGD+ Practitioner:", round(ind_igd_plus(normalized_practitioner_front), 3))