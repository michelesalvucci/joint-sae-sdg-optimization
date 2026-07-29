from pymoo.indicators.epsilon import Epsilon
from common import normalize_front, load_front, RESULTS_PATH
from pathlib import Path


# Load reference front (all the non-dominated solutions across the baselines)
reference_front = load_front(
    RESULTS_PATH / "reference-front.csv"
)
normalized_reference_front = normalize_front(reference_front)

# Joint-optimization Pareto front
joint_front = load_front(
    RESULTS_PATH / "R2_95" / "final_pareto_front.csv"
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

# Calculate Additive Epsilon Indicator
ind_eps = Epsilon(normalized_reference_front, additive=False)

print("Epsilon Joint:", round(ind_eps(normalized_joint_front), 3))
print("Epsilon Model-only:", round(ind_eps(normalized_model_front), 3))
print("Epsilon Cloud-only:", round(ind_eps(normalized_cloud_front), 3))
print("Epsilon Practitioner baseline:", round(ind_eps(normalized_practitioner_front), 3))
