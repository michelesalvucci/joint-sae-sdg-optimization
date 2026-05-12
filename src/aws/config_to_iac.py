import json
from typing import Any

import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pathlib import Path
from aws.utils import compute_parallelism
from aws.constants import EVALUATOR_IMAGE_REPO, EVALUATOR_IMAGE_VERSION, GENERATOR_IMAGE_REPO, GENERATOR_IMAGE_VERSION, RESULTS_BUCKET_NAME, STACK_NAME
from aws.resources.networking import config_to_network
from aws.resources.functions import config_to_metrics_function, config_to_scale_in_function, config_to_storage_orchestrator_function, config_to_teardown_function
from aws.resources.storage import config_to_storage
from aws.resources.ecs_cluster import config_to_cluster
from aws.resources.pipeline import config_to_pipeline
from aws.resources.instances import config_to_instances
from entity.configuration_set_aws import ConfigurationSetAWS


def _ecr_repo_arn(repo_name: str) -> dict:
    """Return the ECR repository ARN using AWS::AccountId / AWS::Region pseudo-parameters."""
    return {"Fn::Sub": f"arn:aws:ecr:${{AWS::Region}}:${{AWS::AccountId}}:repository/{repo_name}"}


def config_to_cloudformation(config: ConfigurationSetAWS, generator_seed: int = 157, evaluator_seed: int = 42) -> dict[str, Any]:
    pricing_strategy = config.get_pricing_strategy()
    storage_tier     = config.get_storage_type()
    if storage_tier.startswith("S3"):
        storage_type = "S3"
        storage_perf = "Standard"
    elif storage_tier.startswith("EBS"):
        storage_type = "EBS"
        storage_perf = "Performance" if "io2" in storage_tier.lower() else "Standard"
    elif storage_tier.startswith("EFS"):
        storage_type = "EFS"
        storage_perf = "Bursting"
    else:
        raise ValueError(f"Unsupported storage type: {storage_tier}")

    parallelism      = compute_parallelism(config)

    generator_instance_count = parallelism["ec2_instances"]
    trainer_instance_count = 1

    # Template
    template: dict[str, Any] = {
        "AWSTemplateFormatVersion": "2010-09-09",
        "Description": (
            f"Pipeline IaC - generator: {config.get_generator_instance_type()}, evaluator: {config.get_evaluator_instance_type()}, {pricing_strategy}, "
            f"{storage_tier}, {parallelism['task_replicas']} replica(s). "
            f"Generated from ConfigurationSet.encode() = {config.encode()}"
        ),
        "Parameters": {
            "GeneratorImage": {
                "Type": "String",
                "Default": GENERATOR_IMAGE_REPO,
                "Description": "ECR repository name for the generator image (without account/region prefix or tag).",
            },
            "GeneratorImageVersion": {
                "Type": "String",
                "Default": GENERATOR_IMAGE_VERSION,
                "Description": "Image tag for the generator container.",
            },
            "EvaluatorImage": {
                "Type": "String",
                "Default": EVALUATOR_IMAGE_REPO,
                "Description": "ECR repository name for the evaluator image (without account/region prefix or tag).",
            },
            "EvaluatorImageVersion": {
                "Type": "String",
                "Default": EVALUATOR_IMAGE_VERSION,
                "Description": "Image tag for the evaluator container.",
            },
            "ResultsBucketName": {
                "Type": "String",
                "Default": RESULTS_BUCKET_NAME,
                "Description": "Existing S3 bucket name used to persist evaluation results and cost reports.",
            },
            "Category": {
                "Type": "String",
                "Description": "Object category to generate and evaluate (e.g. airplane, drone, screw).",
                "Default": "airplane"
            },
        },
        "Resources": {},
        "Outputs": {},
    }

    resources = template["Resources"]
    outputs   = template["Outputs"]

    # ================================================================ #
    #  VPC (default VPC reference – production would parameterise)       #
    # ================================================================ #
    resources = config_to_network(resources, config, storage_type)

    # ================================================================ #
    #  EC2 Instances & Auto Scaling Groups (ASGs)                             #
    # ================================================================ #
    generator_capacity_provider_name = f"{STACK_NAME}-generator-cp"
    evaluator_capacity_provider_name = f"{STACK_NAME}-trainer-evaluator-cp"

    ecr_repository_arns = [
        _ecr_repo_arn(GENERATOR_IMAGE_REPO),
        _ecr_repo_arn(EVALUATOR_IMAGE_REPO),
    ]
    resources = config_to_instances(resources, config, storage_type, storage_perf, generator_instance_count, trainer_instance_count, ecr_repository_arns)

    # ================================================================ #
    #  Storage resources                                                 #
    # ================================================================ #
    resources = config_to_storage(resources, config, storage_type, storage_perf)

    # ================================================================ #
    #  ECS Cluster
    # ================================================================ #
    resources = config_to_cluster(resources, config,
                                  generator_capacity_provider_name, evaluator_capacity_provider_name, storage_type, parallelism,
                                  generator_seed, evaluator_seed,
                                  ecr_repository_arns
                                  )

    # ================================================================ #
    #  Lambda – Metrics collector & cost calculator                      #
    # ================================================================ #
    resources = config_to_metrics_function(resources, config, storage_type, storage_perf, generator_instance_count, trainer_instance_count)

    resources = config_to_scale_in_function(resources, config)

    resources = config_to_teardown_function(resources, config, storage_type)

    resources = config_to_storage_orchestrator_function(resources, config, storage_type)

    # ================================================================ #
    #  Step Functions
    # ================================================================ #
    resources = config_to_pipeline(resources, config,
        parallelism,
        storage_type,
        generator_capacity_provider_name,
        evaluator_capacity_provider_name,
        generator_instance_count,
        trainer_instance_count
    )

    # ================================================================ #
    #  Outputs                                                           #
    # ================================================================ #
    outputs["StateMachineArn"] = {
        "Value": {"Ref": "PipelineStateMachine"},
    }
    outputs["ClusterName"] = {
        "Value": {"Ref": "ECSCluster"},
    }
    outputs["102307084ConfigEncoded"] = {
        "Value": config.encode(),
    }
    outputs["ResultsBucketName"] = {
        "Value": {"Ref": "ResultsBucketName"},
    }
    if storage_type == "S3":
        outputs["DataBucketName"] = {
            "Value": {"Ref": "DataBucket"},
        }
    return template


# ====================================================================== #
#  CLI entry point                                                         #
# ====================================================================== #

if __name__ == "__main__":
    # Example: generate template for a sample configuration
    sample = ConfigurationSetAWS(
        num_inference_steps=100,
        resolution=640,
        scheduler=3,
        num_generated_images=100,
        generator_instance_type=2,
        evaluator_instance_type=0,
        pricing_strategy=1,
        compute_units=2,
        storage_type=3
    )

    template = config_to_cloudformation(sample, generator_seed=157, evaluator_seed=42)
    config_encoded = sample.encode()
    output_dir = Path(__file__).parent.parent.parent / "configurations" / "aws"
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = output_dir / f"pipeline_template_{config_encoded}.json"
    if not filename.exists():
        with filename.open("w") as f:
            json.dump(template, f, indent=2, default=str)

    print(f"Template written to {filename}")
    print(f"Config: {sample.encode()}")
    print(f"Instance: {sample.get_instance_type()}, Pricing: {sample.get_pricing_strategy()}")
    print(f"Storage: {sample.get_storage_type()}/{sample.get_storage_performance()}")
    print(f"Parallelism: {compute_parallelism(sample)}")
    print(f"Generator image: {GENERATOR_IMAGE_REPO}:{GENERATOR_IMAGE_VERSION}")
    print(f"Evaluator image: {EVALUATOR_IMAGE_REPO}:{EVALUATOR_IMAGE_VERSION}")
    print(f"Budget threshold: $1.00")
