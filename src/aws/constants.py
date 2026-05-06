STACK_NAME: str = "Salvucci-102307084-Stack"
RESULTS_BUCKET_NAME: str = "salvucci-102307084-pipeline-results"

AZ_SUBNETS = [
    ("A", "eu-central-1a", "10.0.1.0/24"),
    ("B", "eu-central-1b", "10.0.2.0/24"),
    ("C", "eu-central-1c", "10.0.3.0/24"),
]

# AZ_SUBNETS = [
#     ("A", "us-east-1a", "10.0.1.0/24"),
#     ("B", "us-east-1b", "10.0.2.0/24"),
#     ("C", "us-east-1c", "10.0.3.0/24"),
# ]

ROOT_VOLUME_SIZE=30

GENERATOR_IMAGE: str = "492450522567.dkr.ecr.eu-central-1.amazonaws.com/salvucci-102307084-synthetic-dataset-generator:2026.03.21.2"
EVALUATOR_IMAGE: str = "492450522567.dkr.ecr.eu-central-1.amazonaws.com/salvucci-102307084-synthetic-dataset-evaluator:2026.03.25.1"