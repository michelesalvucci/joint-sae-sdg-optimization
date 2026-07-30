from pymoo.indicators.igd import IGD
from pymoo.indicators.igd_plus import IGDPlus

from common import normalize_front, load_front, RESULTS_PATH


def compute_igd() -> None:
    """Compute and print IGD and IGD+ indicators for each Pareto front.

    All fronts are normalised to [0, 1]^3 before evaluation so that the three
    objectives (accuracy, runtime, cost) are treated on an equal scale.

    Fronts evaluated:
    - Joint optimisation  (R2)
    - Model-only baseline (B1)
    - Cloud-only baseline (B2)
    - Practitioner baseline (efs-based)
    """
    # Load reference front (all non-dominated solutions across the baselines)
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

    # Initialise both indicators once against the (normalised) reference front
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


if __name__ == "__main__":
    compute_igd()