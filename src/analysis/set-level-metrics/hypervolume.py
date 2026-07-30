from pymoo.indicators.hv import HV

import numpy as np
from common import normalize_front, load_front, RESULTS_PATH


def compute_hypervolume() -> None:
    """Compute and print the Hypervolume (HV) indicator for each Pareto front.

    All fronts are normalised to [0, 1]^3 before evaluation.  The reference
    point is set to (0.0, 1.0, 1.0), corresponding to the worst acceptable
    values in normalised space.

    Fronts evaluated:
    - Joint optimisation  (R2)
    - Model-only baseline (B1)
    - Cloud-only baseline (B2)
    - Practitioner baseline (efs-based)
    """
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

    # Initialise HV indicator; ref_point anchors the dominated-volume calculation
    ind_hv = HV(ref_point=np.array([0.000, 1.000, 1.000]))

    print("Hypervolume Joint:", round(ind_hv(normalized_joint_front), 3))
    print("Hypervolume Model:", round(ind_hv(normalized_model_front), 3))
    print("Hypervolume Cloud:", round(ind_hv(normalized_cloud_front), 3))
    print("Hypervolume Practitioner:", round(ind_hv(normalized_practitioner_front), 3))


if __name__ == "__main__":
    compute_hypervolume()

