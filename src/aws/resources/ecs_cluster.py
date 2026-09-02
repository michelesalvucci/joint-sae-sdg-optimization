import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).parent.parent.parent))
from entity.aws_sdg_configuration_set import AwsSdgConfigurationSet
from aws.constants import STACK_NAME
from aws.resources.tags import get_cost_tags, get_iu_tags


def config_to_cluster(resources: dict, config: AwsSdgConfigurationSet,
    generator_capacity_provider_name: str,
    evaluator_capacity_provider_name: str,
    storage_type: str,
    parallelism: dict[str, int],
    generator_seed: int,
    evaluator_seed: int,
    ecr_repository_arns: list[str],
    classes: list[str]
) -> dict:
    cost_tags = get_cost_tags(config)
    iu_tags = get_iu_tags()

    resources["ECSCluster"] = {
        "Type": "AWS::ECS::Cluster",
        "Properties": {
            "ClusterName": f"{STACK_NAME}-cluster",
            "Tags": cost_tags + iu_tags,
        },
    }
    resources["GeneratorCapacityProvider"] = {
        "Type": "AWS::ECS::CapacityProvider",
        "Properties": {
            "Name": generator_capacity_provider_name,
            "AutoScalingGroupProvider": {
                "AutoScalingGroupArn": {"Fn::GetAtt": ["GeneratorAutoScalingGroup", "AutoScalingGroupARN"]},
                "ManagedScaling": {
                    "Status": "DISABLED",
                },
                "ManagedTerminationProtection": "ENABLED",
            },
            "Tags": cost_tags + iu_tags,
        },
    }
    resources["TrainerEvaluatorCapacityProvider"] = {
        "Type": "AWS::ECS::CapacityProvider",
        "Properties": {
            "Name": evaluator_capacity_provider_name,
            "AutoScalingGroupProvider": {
                "AutoScalingGroupArn": {"Fn::GetAtt": ["TrainerEvaluatorAutoScalingGroup", "AutoScalingGroupARN"]},
                "ManagedScaling": {
                    "Status": "DISABLED",
                },
                "ManagedTerminationProtection": "ENABLED",
            },
            "Tags": cost_tags + iu_tags,
        },
    }
    resources["ECSClusterCapacityProviderAssociations"] = {
        "Type": "AWS::ECS::ClusterCapacityProviderAssociations",
        "DependsOn": [
            "GeneratorCapacityProvider",
            "TrainerEvaluatorCapacityProvider",
        ],
        "Properties": {
            "Cluster": {"Ref": "ECSCluster"},
            "CapacityProviders": [
                {"Ref": "GeneratorCapacityProvider"},
                {"Ref": "TrainerEvaluatorCapacityProvider"},
            ],
            "DefaultCapacityProviderStrategy": [{
                "CapacityProvider": {"Ref": "GeneratorCapacityProvider"},
                "Weight": 1,
            }],
        },
    }

    generator_needs_data_mount = storage_type in {"EBS", "EFS"}
    evaluator_needs_data_mount = storage_type in {"S3", "EBS", "EFS"}
    shared_data_volume = {
        "Name": "data-volume",
        "Host": {"SourcePath": "/mnt/data"},
    }

    generator_container: dict[str, Any] = {
        "Name": "generator",
        "Image": {"Fn::Sub": "${AWS::AccountId}.dkr.ecr.${AWS::Region}.amazonaws.com/${GeneratorImage}:${GeneratorImageVersion}"},
        "Essential": True,
        "Memory": 12288,
        "Environment": _get_model_env(config, storage_type, parallelism, generator_seed, classes),
        "ResourceRequirements": [{
            "Type": "GPU",
            "Value": str(parallelism["gpus_per_task"]),
        }],
        "LogConfiguration": {
            "LogDriver": "awslogs",
            "Options": {
                "awslogs-group": {"Ref": "LogGroup"},
                "awslogs-region": {"Ref": "AWS::Region"},
                "awslogs-stream-prefix": "generator",
            },
        },
    }
    if generator_needs_data_mount:
        generator_container["MountPoints"] = [{
            "SourceVolume": "data-volume",
            "ContainerPath": "/data",
        }]

    evaluator_env: list[dict] = [
        {"Name": "STORAGE_TYPE",    "Value": storage_type},
        {"Name": "CONFIG_ENCODED",  "Value": config.encode()},
        {"Name": "RESULTS_BUCKET",  "Value": {"Ref": "ResultsBucketName"}},
        {"Name": "SPLIT_SEED",      "Value": evaluator_seed},
        {"Name": "TOTAL_IMAGES",    "Value": str(config.get_num_generated_images())},
        {"Name": "RESOLUTION",      "Value": str(config.get_resolution())},
        {"Name": "CLASSES",         "Value": ",".join(classes)}
    ]
    if storage_type == "S3":
        evaluator_env.append({"Name": "DATA_BUCKET_NAME", "Value": {"Fn::Sub": "${DataBucket}"}})
        evaluator_env.append({"Name": "DATA_MOUNT_PATH", "Value": "/data"})
    else:
        evaluator_env.append({"Name": "DATA_MOUNT_PATH", "Value": "/data"})

    evaluator_container: dict[str, Any] = {
        "Name": "evaluator",
        "Image": {"Fn::Sub": "${AWS::AccountId}.dkr.ecr.${AWS::Region}.amazonaws.com/${EvaluatorImage}:${EvaluatorImageVersion}"},
        "Essential": True,
        "Memory": 12288,
        "Environment": evaluator_env,
        "ResourceRequirements": [{
            "Type": "GPU",
            "Value": str(min(1, AwsSdgConfigurationSet._GPU_PER_INSTANCE[config.get_generator_instance_type()])),
        }],
        "LogConfiguration": {
            "LogDriver": "awslogs",
            "Options": {
                "awslogs-group": {"Ref": "LogGroup"},
                "awslogs-region": {"Ref": "AWS::Region"},
                "awslogs-stream-prefix": "evaluator",
            },
        },
    }
    if evaluator_needs_data_mount:
        evaluator_container["MountPoints"] = [{
            "SourceVolume": "data-volume",
            "ContainerPath": "/data",
        }]

    resources["GeneratorTask"] = {
        "Type": "AWS::ECS::TaskDefinition",
        "Properties": {
            "Family": f"{STACK_NAME}-generator",
            "NetworkMode": "host",
            "RequiresCompatibilities": ["EC2"],
            "ExecutionRoleArn": {"Fn::GetAtt": ["ECSTaskExecutionRole", "Arn"]},
            "TaskRoleArn": {"Fn::GetAtt": ["ECSTaskRole", "Arn"]},
            "Cpu": str(AwsSdgConfigurationSet._VCPU_PER_INSTANCE[config.get_generator_instance_type()] * 1024),
            "ContainerDefinitions": [generator_container],
            **({"Volumes": [shared_data_volume]} if generator_needs_data_mount else {}),
            "Tags": cost_tags + iu_tags,
        },
    }
    resources["TrainerEvaluatorTask"] = {
        "Type": "AWS::ECS::TaskDefinition",
        "Properties": {
            "Family": f"{STACK_NAME}-trainer-evaluator",
            "NetworkMode": "host",
            "RequiresCompatibilities": ["EC2"],
            "ExecutionRoleArn": {"Fn::GetAtt": ["ECSTaskExecutionRole", "Arn"]},
            "TaskRoleArn": {"Fn::GetAtt": ["ECSTaskRole", "Arn"]},
            "Cpu": str(AwsSdgConfigurationSet._VCPU_PER_INSTANCE[config.get_evaluator_instance_type()] * 1024),
            "ContainerDefinitions": [evaluator_container],
            **({"Volumes": [shared_data_volume]} if evaluator_needs_data_mount else {}),
            "Tags": cost_tags + iu_tags,
        },
    }

    # ================================================================ #
    #  ECS Task Execution Role                                          #
    # ================================================================ #
    resources["ECSTaskExecutionRole"] = {
        "Type": "AWS::IAM::Role",
        "Properties": {
            "AssumeRolePolicyDocument": {
                "Version": "2012-10-17",
                "Statement": [{
                    "Effect": "Allow",
                    "Principal": {"Service": "ecs-tasks.amazonaws.com"},
                    "Action": "sts:AssumeRole",
                }],
            },
            "Policies": [{
                "PolicyName": "TaskExecutionAccess",
                "PolicyDocument": {
                    "Version": "2012-10-17",
                    "Statement": [
                        {
                            "Effect": "Allow",
                            "Action": ["ecr:GetAuthorizationToken"],
                            "Resource": "*",
                        },
                        {
                            "Effect": "Allow",
                            "Action": [
                                "ecr:BatchCheckLayerAvailability",
                                "ecr:BatchGetImage",
                                "ecr:GetDownloadUrlForLayer",
                            ],
                            "Resource": ecr_repository_arns,
                        },
                        {
                            "Effect": "Allow",
                            "Action": [
                                "logs:CreateLogStream",
                                "logs:PutLogEvents",
                            ],
                            "Resource": [
                                {"Fn::GetAtt": ["LogGroup", "Arn"]},
                                {
                                    "Fn::Sub": [
                                        "${LogGroupArn}:*",
                                        {"LogGroupArn": {"Fn::GetAtt": ["LogGroup", "Arn"]}},
                                    ],
                                },
                            ],
                        },
                    ],
                },
            }],
            "Tags": cost_tags + iu_tags,
        },
    }

    # ================================================================ #
    #  ECS Task Role (runtime permissions for the container)            #
    # ================================================================ #
    # S3:  il container accede al bucket via SDK – servono policy IAM.
    # EBS: il volume è montato dall'ECS agent a livello OS (/data) e
    #      il container ci scrive direttamente via filesystem; non servono
    #      policy IAM aggiuntive (accesso controllato dal mount del volume).
    task_role_policies: list[dict] = []
    if storage_type == "S3":
        task_role_policies.append({
            "PolicyName": "S3DataAccess",
            "PolicyDocument": {
                "Version": "2012-10-17",
                "Statement": [{
                    "Effect": "Allow",
                    "Action": ["s3:GetObject", "s3:PutObject", "s3:ListBucket", "s3:DeleteObject"],
                    "Resource": [
                        {"Fn::Sub": "arn:aws:s3:::${DataBucket}"},
                        {"Fn::Sub": "arn:aws:s3:::${DataBucket}/*"},
                    ],
                }],
            },
        })
    task_role_policies.append({
        "PolicyName": "ResultsBucketAccess",
        "PolicyDocument": {
            "Version": "2012-10-17",
            "Statement": [{
                "Effect": "Allow",
                "Action": ["s3:PutObject"],
                "Resource": {"Fn::Sub": "arn:aws:s3:::${ResultsBucketName}/*"},
            }],
        },
    })
    resources["ECSTaskRole"] = {
        "Type": "AWS::IAM::Role",
        "Properties": {
            "AssumeRolePolicyDocument": {
                "Version": "2012-10-17",
                "Statement": [{
                    "Effect": "Allow",
                    "Principal": {"Service": "ecs-tasks.amazonaws.com"},
                    "Action": "sts:AssumeRole",
                }],
            },
            "Policies": task_role_policies,
            "Tags": cost_tags + iu_tags,
        },
    }

    # =============================================================== #
    #  CloudWatch Logs for ECS Task logging                                   #
    # =============================================================== #
    resources["LogGroup"] = {
        "Type": "AWS::Logs::LogGroup",
        "Properties": {
            "LogGroupName": f"/ecs/{STACK_NAME}-pipeline",
            "RetentionInDays": 30,
            "Tags": cost_tags + iu_tags,
        },
    }

    return resources


def _get_model_env(config: AwsSdgConfigurationSet, storage_type: str, parallelism: dict[str, int], generator_seed: int, classes: list[str]) -> list[dict[str, str]]:
    model_env = [
        {"Name": "NUM_INFERENCE_STEPS",            "Value": str(config.get_num_inference_steps())},
        {"Name": "RESOLUTION",                     "Value": str(config.get_resolution())},
        {"Name": "SCHEDULER",                      "Value": config.get_scheduler()},
        {"Name": "TOTAL_IMAGES",                   "Value": str(config.get_num_generated_images())},
        {"Name": "TOTAL_TASKS",                    "Value": str(parallelism["task_replicas"])},
        {"Name": "COMPUTE_UNITS",                  "Value": str(config.get_compute_units())},
        {"Name": "STORAGE_TYPE",                   "Value": storage_type},
        {"Name": "CONFIG_ENCODED",                 "Value": config.encode()},
        {"Name": "BASE_SEED",                      "Value": generator_seed},
        {"Name": "CLASSES",                        "Value": ",".join(classes)}
    ]
    if storage_type == "S3":
        model_env.append({"Name": "DATA_BUCKET_NAME", "Value": {"Fn::Sub": "${DataBucket}"}})
    else:  # EBS/EFS
        model_env.append({"Name": "DATA_MOUNT_PATH", "Value": "/data"})
    return model_env
