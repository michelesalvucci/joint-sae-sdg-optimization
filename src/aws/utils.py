import os as _os, sys as _sys
_src = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")
if _src not in _sys.path:
    _sys.path.insert(0, _src)

import math
from typing import Any
from entity.aws_sdg_configuration_set import AwsSdgConfigurationSet


# On-demand hourly rates (USD/hr) – eu-central-1
INSTANCE_HOURLY_RATE: dict[str, float] = {
    # T4 (G4dn)
    "g4dn.xlarge":  0.658,
    "g4dn.2xlarge": 0.940,
    "g4dn.4xlarge": 1.505,
    "g4dn.8xlarge": 2.720,
    # A10G (g5)
    "g5.xlarge":    1.258,
    "g5.2xlarge":   1.516,
    "g5.4xlarge":   2.031,
    "g5.8xlarge":   3.061,
    # L4 Tensor Core (g6)
    "g6.xlarge":    1.006,
    "g6.2xlarge":   1.222,
    "g6.4xlarge":   1.655,
    "g6.8xlarge":   2.519,
    # L40S Tensor Core (g6e)
    "g6e.xlarge":   2.327,
    "g6e.2xlarge":  2.804,
    "g6e.4xlarge":  3.757,
    "g6e.8xlarge":  5.663,
}

# Storage cost per GB/month (used to normalise per-run cost)
STORAGE_COST_GB_MONTH: dict[tuple[str, str], float] = {
    ("S3",  "Standard"):    0.0245,
    ("EBS", "Standard"):    0.0952,   # gp3
    ("EBS", "Performance"): 0.1490,   # io2
    ("EFS", "Bursting"):    0.3600,
}
S3_PUT_LIST_REQUEST_COST_PER_1000: float = 0.0054
S3_GET_REQUEST_COST_PER_1000: float = 0.0004
EFS_READ_COST_PER_GB: float = 0.04
EFS_WRITE_COST_PER_GB: float = 0.07

# io2: every provisioned IOPS is billed at $0.149/IOPS-month (no free baseline).
# gp3 is not relevant here because this codebase never provisions IOPS above the
# free 3,000 baseline, so the incremental gp3 IOPS charge ($0.006/IOPS-month) is 0.
EBS_IOPS_COST_PER_IOPS_MONTH: float = 0.149


def compute_parallelism(config: AwsSdgConfigurationSet) -> dict[str, Any]:
    """Determine ECS task replica count, per-task GPU allocation, and image distribution.

    Ogni task riceve esplicitamente il numero di immagini da generare
    (images_per_task) tramite variabile d'ambiente, indipendentemente
    dal consumo di risorse dell'istanza.
    """
    instance_type = config.get_generator_instance_type()
    gpus_per_node = AwsSdgConfigurationSet._GPU_PER_INSTANCE[instance_type]
    compute_units = config.get_compute_units()
    total_images  = config.get_num_generated_images()

    if compute_units <= gpus_per_node:
        replicas = 1
        gpus_per_task = compute_units
        ec2_instances = 1
    else:
        replicas = math.ceil(compute_units / gpus_per_node)
        gpus_per_task = gpus_per_node
        ec2_instances = replicas

    # Distribuzione esplicita delle immagini tra i task
    base, remainder = divmod(total_images, replicas)
    task_assignments: list[dict[str, int]] = []
    for i in range(replicas):
        count = base + (1 if i < remainder else 0)
        task_assignments.append({
            "task_index": i,
            "images_to_generate": count,
        })

    return {
        "task_replicas": replicas,
        "gpus_per_task": gpus_per_task,
        "ec2_instances": ec2_instances,
        "total_images": total_images,
        "task_assignments": task_assignments,
    }
