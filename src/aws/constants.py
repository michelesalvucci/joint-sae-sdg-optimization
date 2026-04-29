STACK_NAME: str = "ThesisPipelineStack"
RESULTS_BUCKET_NAME: str = "thesis-pipeline-results"

ROOT_VOLUME_SIZE=30

GENERATOR_IMAGE: str = "492450522567.dkr.ecr.us-east-1.amazonaws.com/synthetic-dataset-generator:2026.03.21.2"
EVALUATOR_IMAGE: str = "492450522567.dkr.ecr.us-east-1.amazonaws.com/synthetic-dataset-evaluator:2026.03.25.1"