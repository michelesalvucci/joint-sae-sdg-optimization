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

# Account-agnostic repo+version – account and region are resolved at deploy time via AWS::AccountId / AWS::Region
GENERATOR_IMAGE_REPO: str = "salvucci-102307084-synthetic-dataset-generator"
GENERATOR_IMAGE_VERSION: str = "2026.06.27.2"
EVALUATOR_IMAGE_REPO: str = "salvucci-102307084-synthetic-dataset-evaluator"
EVALUATOR_IMAGE_VERSION: str = "2026.06.27.2"