import math
import sys, os
from pathlib import Path
from typing import Any

_LAMBDA_SRC_DIR = Path(__file__).parent.parent / "lambda_src"
sys.path.append(str(Path(__file__).parent.parent.parent))
from entity.configuration_set_aws import ConfigurationSetAWS
from aws.constants import ROOT_VOLUME_SIZE, STACK_NAME
from aws.resources.tags import get_cost_tags, get_iu_tags
from aws.utils import EFS_READ_COST_PER_GB, EFS_WRITE_COST_PER_GB, INSTANCE_HOURLY_RATE, PRICING_COST_MULT, STORAGE_COST_GB_MONTH
from aws.resources.storage import set_ebs_provisioned_storage


def config_to_metrics_function(resources: dict, config: ConfigurationSetAWS, storage_type: str, 
                               storage_perf: str,
                               generator_instance_count: int,
                               trainer_instance_count: int
)  -> dict:
    # ─── EBS volume config ──────────────────────────────────────────
    total_ebs_provisioned_gb, _, _, ebs_iops_cost_month, _ = set_ebs_provisioned_storage(config, storage_type, storage_perf)

    # ─── Cost calculation constants for Lambda ──────────────────────
    generator_hourly_rate = INSTANCE_HOURLY_RATE[config.get_generator_instance_type()]
    evaluator_hourly_rate = INSTANCE_HOURLY_RATE[config.get_evaluator_instance_type()]
    pricing_mult  = PRICING_COST_MULT[config.get_pricing_strategy()]
    storage_key   = (storage_type, storage_perf)
    storage_gb_mo = STORAGE_COST_GB_MONTH.get(storage_key, 0.023)

    metrics_lambda_code = (_LAMBDA_SRC_DIR / "metrics_handler.py").read_text()
    metrics_lambda_policies = [{
        "PolicyName": "CostExplorerReadOnly",
        "PolicyDocument": {
            "Version": "2012-10-17",
            "Statement": [{
                "Effect": "Allow",
                "Action": [
                    "ce:GetCostAndUsage",
                    "cloudwatch:GetMetricData",
                    "logs:GetLogEvents",
                    "logs:FilterLogEvents",
                    "ec2:DescribeSpotPriceHistory",
                    "ec2:DescribeVolumes",
                    "ec2:DescribeInstances",
                    "ec2:DescribeVolumeStatus",
                ],
                "Resource": "*",
            }],
        },
    }, {
        "PolicyName": "ResultsBucketWrite",
        "PolicyDocument": {
            "Version": "2012-10-17",
            "Statement": [{
                "Effect": "Allow",
                "Action": ["s3:PutObject"],
                "Resource": {"Fn::Sub": "arn:aws:s3:::${ResultsBucketName}/*"},
            }],
        },
    }]

    resources["MetricsLambdaRole"] = {
        "Type": "AWS::IAM::Role",
        "Properties": {
            "AssumeRolePolicyDocument": {
                "Version": "2012-10-17",
                "Statement": [{
                    "Effect": "Allow",
                    "Principal": {"Service": "lambda.amazonaws.com"},
                    "Action": "sts:AssumeRole",
                }],
            },
            "ManagedPolicyArns": [
                "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole",
            ],
            "Policies": metrics_lambda_policies,
            "Tags": get_cost_tags(config) + get_iu_tags(),
        },
    }

    resources["MetricsLambda"] = {
        "Type": "AWS::Lambda::Function",
        "Properties": {
            "FunctionName": f"{STACK_NAME}-metrics",
            "Runtime": "python3.12",
            "Handler": "index.handler",
            "Timeout": 60,
            "MemorySize": 256,
            "Role": {"Fn::GetAtt": ["MetricsLambdaRole", "Arn"]},
            "Environment": {
                "Variables": {
                    "RESULTS_BUCKET":           {"Ref": "ResultsBucketName"},
                    "TAG_KEY":                  "102307084ConfigEncoded",
                    "TAG_VALUE":                config.encode(),
                    "GENERATOR_HOURLY_RATE":    str(generator_hourly_rate),
                    "EVALUATOR_HOURLY_RATE":    str(evaluator_hourly_rate),
                    "PRICING_MULT":             str(pricing_mult),
                    "STORAGE_GB_MONTH":         str(storage_gb_mo),
                    "GENERATOR_INSTANCE_TYPE":  config.get_generator_instance_type(),
                    "EVALUATOR_INSTANCE_TYPE":  config.get_evaluator_instance_type(),
                    "STORAGE_TYPE":             storage_type,
                    "STORAGE_PERF":             storage_perf,
                    "COMPUTE_UNITS":            str(config.get_compute_units()),
                    "GENERATOR_INSTANCE_COUNT": str(generator_instance_count),
                    "TRAINER_INSTANCE_COUNT":   str(trainer_instance_count),
                    "EBS_PROVISIONED_GB":       str(total_ebs_provisioned_gb) if storage_type == "EBS" else "0",
                    "EBS_IOPS_COST_MONTH":      str(ebs_iops_cost_month) if storage_type == "EBS" else "0",
                    "ROOT_EBS_GB":              str(ROOT_VOLUME_SIZE),
                    "ROOT_EBS_GB_MONTH":        str(STORAGE_COST_GB_MONTH[("EBS", "Standard")]),
                    "EFS_READ_COST_PER_GB":     str(EFS_READ_COST_PER_GB) if storage_type == "EFS" else "0",
                    "EFS_WRITE_COST_PER_GB":    str(EFS_WRITE_COST_PER_GB) if storage_type == "EFS" else "0",
                },
            },
            "Code": {"ZipFile": metrics_lambda_code},
            "Tags": get_cost_tags(config) + get_iu_tags(),
        },
    }

    return resources


def config_to_scale_in_function(resources: dict, config: ConfigurationSetAWS) -> dict:

    scale_in_handler_code = (_LAMBDA_SRC_DIR / "scale_in_handler.py").read_text()
    resources["ScaleInHandlerLambdaRole"] = {
        "Type": "AWS::IAM::Role",
        "Properties": {
            "AssumeRolePolicyDocument": {
                "Version": "2012-10-17",
                "Statement": [{
                    "Effect": "Allow",
                    "Principal": {"Service": "lambda.amazonaws.com"},
                    "Action": "sts:AssumeRole",
                }],
            },
            "ManagedPolicyArns": [
                "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole",
            ],
            "Policies": [{
                "PolicyName": "ScaleInProtectionRemoval",
                "PolicyDocument": {
                    "Version": "2012-10-17",
                    "Statement": [
                        {
                            "Effect": "Allow",
                            "Action": [
                                "ecs:ListContainerInstances",
                                "ecs:DescribeContainerInstances",
                            ],
                            "Resource": [
                                {"Fn::GetAtt": ["ECSCluster", "Arn"]},
                                {"Fn::Sub": "arn:aws:ecs:${AWS::Region}:${AWS::AccountId}:container-instance/${ECSCluster}/*"},
                            ],
                        },
                        {
                            "Effect": "Allow",
                            "Action": ["autoscaling:SetInstanceProtection"],
                            "Resource": [
                                {"Fn::Sub": "arn:aws:autoscaling:${AWS::Region}:${AWS::AccountId}:autoScalingGroup:*:autoScalingGroupName/${GeneratorAutoScalingGroup}"},
                                {"Fn::Sub": "arn:aws:autoscaling:${AWS::Region}:${AWS::AccountId}:autoScalingGroup:*:autoScalingGroupName/${TrainerEvaluatorAutoScalingGroup}"},
                            ],
                        },
                    ],
                },
            }],
            "Tags": get_cost_tags(config) + get_iu_tags(),
        },
    }
    resources["ScaleInHandlerLambda"] = {
        "Type": "AWS::Lambda::Function",    
        "Properties": {
            "FunctionName": f"{STACK_NAME}-scale-in",
            "Runtime": "python3.12",
            "Handler": "index.handler",
            "Timeout": 60,
            "MemorySize": 128,
            "Role": {"Fn::GetAtt": ["ScaleInHandlerLambdaRole", "Arn"]},
            "Environment": {
                "Variables": {
                    "ECS_CLUSTER": {"Ref": "ECSCluster"},
                },
            },
            "Code": {"ZipFile": scale_in_handler_code},
            "Tags": get_cost_tags(config) + get_iu_tags(),
        },
    }

    return resources


def config_to_teardown_function(resources: dict, config: ConfigurationSetAWS, storage_type: str) -> dict:
    teardown_lambda_code = (_LAMBDA_SRC_DIR / "teardown_handler.py").read_text()
    teardown_function_name = f"{STACK_NAME}-teardown"
    teardown_policy_statements: list[dict[str, Any]] = [
        {
            "Effect": "Allow",
            "Action": ["ecs:ListTasks"],
            "Resource": "*",
        },
        {
            "Effect": "Allow",
            "Action": ["ecs:StopTask"],
            "Resource": {"Fn::Sub": "arn:aws:ecs:${AWS::Region}:${AWS::AccountId}:task/${ECSCluster}/*"},
        },
        {
            "Effect": "Allow",
            "Action": ["cloudformation:DeleteStack"],
            "Resource": {"Fn::Sub": (
                "arn:aws:cloudformation:${AWS::Region}:${AWS::AccountId}"
                f":stack/{STACK_NAME}/*"
            )},
        },
        {
            "Effect": "Allow",
            "Action": ["lambda:InvokeFunction"],
            "Resource": {"Fn::Sub": (
                "arn:aws:lambda:${AWS::Region}:${AWS::AccountId}:function:"
                f"{teardown_function_name}"
            )},
        },
    ]
    if storage_type == "S3":
        teardown_policy_statements.extend([
            {
                "Effect": "Allow",
                "Action": ["s3:ListBucket", "s3:ListBucketVersions"],
                "Resource": {"Fn::Sub": "arn:aws:s3:::${DataBucket}"},
            },
            {
                "Effect": "Allow",
                "Action": ["s3:DeleteObject", "s3:DeleteObjectVersion"],
                "Resource": {"Fn::Sub": "arn:aws:s3:::${DataBucket}/*"},
            },
        ])
    elif storage_type == "EBS":
        teardown_policy_statements.extend([
            {
                "Effect": "Allow",
                "Action": ["ec2:DescribeVolumes"],
                "Resource": "*",
            },
            {
                "Effect": "Allow",
                "Action": ["ec2:DeleteVolume"],
                "Resource": {"Fn::Sub": "arn:aws:ec2:${AWS::Region}:${AWS::AccountId}:volume/*"},
                "Condition": {
                    "StringEquals": {
                        "aws:ResourceTag/aws:cloudformation:stack-name": STACK_NAME,
                    },
                },
            },
        ])
    elif storage_type == "EFS":
        teardown_policy_statements.extend([
            {
                "Effect": "Allow",
                "Action": [
                    "elasticfilesystem:DescribeFileSystems",
                    "elasticfilesystem:DescribeMountTargets",
                    "elasticfilesystem:ListTagsForResource",
                ],
                "Resource": "*",
            },
            {
                "Effect": "Allow",
                "Action": [
                    "elasticfilesystem:DeleteMountTarget",
                    "elasticfilesystem:DeleteFileSystem",
                ],
                "Resource": {"Fn::GetAtt": ["EFSFileSystem", "Arn"]},
            },
        ])
    resources["TeardownLambdaRole"] = {
        "Type": "AWS::IAM::Role",
        "Properties": {
            "AssumeRolePolicyDocument": {
                "Version": "2012-10-17",
                "Statement": [{
                    "Effect": "Allow",
                    "Principal": {"Service": "lambda.amazonaws.com"},
                    "Action": "sts:AssumeRole",
                }],
            },
            "ManagedPolicyArns": [
                "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole",
            ],
            "Policies": [{
                "PolicyName": "TeardownExecution",
                "PolicyDocument": {
                    "Version": "2012-10-17",
                    "Statement": teardown_policy_statements,
                },
            }],
            "Tags": get_cost_tags(config) + get_iu_tags(),
        },
    }
    teardown_env_vars: dict[str, Any] = {
        "STACK_NAME": STACK_NAME,
        "ECS_CLUSTER": {"Ref": "ECSCluster"},
        "STORAGE_TYPE": storage_type,
        "DELETE_DELAY_SECONDS": "20",
        "CONFIG_ENCODED": config.encode(),
    }
    
    if storage_type == "S3":
        teardown_env_vars["DATA_BUCKET_NAME"] = {"Ref": "DataBucket"}
    
    resources["TeardownLambda"] = {
        "Type": "AWS::Lambda::Function",
        "Properties": {
            "FunctionName": teardown_function_name,
            "Runtime": "python3.12",
            "Handler": "index.handler",
            "Timeout": 120,
            "MemorySize": 256,
            "Role": {"Fn::GetAtt": ["TeardownLambdaRole", "Arn"]},
            "Environment": {
                "Variables": teardown_env_vars,
            },
            "Code": {"ZipFile": teardown_lambda_code},
            "Tags": get_cost_tags(config) + get_iu_tags(),
        },
    }

    return resources


def config_to_storage_orchestrator_function(resources: dict, config: ConfigurationSetAWS, storage_type: str) -> dict:
    
    storage_orchestrator_code = (_LAMBDA_SRC_DIR / "storage_orchestrator_handler.py").read_text()
    storage_orchestrator_policy_statements: list[dict[str, Any]] = []
    if storage_type in {"EBS", "EFS"}:
        storage_orchestrator_policy_statements.extend([
            {
                "Effect": "Allow",
                "Action": [
                    "ec2:DescribeInstances",
                    "ec2:DescribeVolumes",
                    "ec2:DescribeVolumeStatus",
                    "ssm:GetCommandInvocation",
                    "ssm:ListCommandInvocations",
                ],
                "Resource": "*",
            },
            {
                "Effect": "Allow",
                "Action": ["ssm:SendCommand"],
                "Resource": {"Fn::Sub": "arn:aws:ssm:${AWS::Region}::document/AWS-RunShellScript"},
            },
            {
                "Effect": "Allow",
                "Action": ["ssm:SendCommand"],
                "Resource": {"Fn::Sub": "arn:aws:ec2:${AWS::Region}:${AWS::AccountId}:instance/*"},
                "Condition": {
                    "StringEquals": {
                        "aws:ResourceTag/NodeRole": ["generator", "evaluator"],
                        "aws:ResourceTag/iu:project": "joint-sae-sdg-optimization",
                    },
                },
            },
        ])
    if storage_type == "EBS":
        storage_orchestrator_policy_statements.extend([
            {
                "Effect": "Allow",
                "Action": ["ec2:AttachVolume", "ec2:DetachVolume"],
                "Resource": {"Fn::Sub": "arn:aws:ec2:${AWS::Region}:${AWS::AccountId}:volume/*"},
                "Condition": {
                    "StringEquals": {
                        "aws:ResourceTag/NodeRole": "generator",
                        "aws:ResourceTag/iu:project": "joint-sae-sdg-optimization",
                    },
                },
            },
            {
                "Effect": "Allow",
                "Action": ["ec2:AttachVolume", "ec2:DetachVolume"],
                "Resource": {"Fn::Sub": "arn:aws:ec2:${AWS::Region}:${AWS::AccountId}:instance/*"},
                "Condition": {
                    "StringEquals": {
                        "aws:ResourceTag/NodeRole": ["generator", "evaluator"],
                        "aws:ResourceTag/iu:project": "joint-sae-sdg-optimization",
                    },
                },
            },
            {
                "Effect": "Allow",
                "Action": ["ec2:DeleteVolume"],
                "Resource": {"Fn::Sub": "arn:aws:ec2:${AWS::Region}:${AWS::AccountId}:volume/*"},
                "Condition": {
                    "StringEquals": {
                        "aws:ResourceTag/NodeRole": "generator",
                        "aws:ResourceTag/iu:project": "joint-sae-sdg-optimization",
                    },
                },
            },
            {
                "Effect": "Allow",
                "Action": ["ec2:ModifyInstanceAttribute"],
                "Resource": [
                    {"Fn::Sub": "arn:aws:ec2:${AWS::Region}:${AWS::AccountId}:instance/*"},
                    {"Fn::Sub": "arn:aws:ec2:${AWS::Region}:${AWS::AccountId}:volume/*"},
                ],
                "Condition": {
                    "StringEquals": {
                        "aws:ResourceTag/iu:project": "joint-sae-sdg-optimization",
                    },
                },
            },
        ])
    if storage_type == "S3":
        storage_orchestrator_policy_statements.append({
            "Effect": "Allow",
            "Action": ["s3:ListBucket"],
            "Resource": {"Fn::Sub": "arn:aws:s3:::${DataBucket}"},
        })

    resources["StorageOrchestratorLambdaRole"] = {
        "Type": "AWS::IAM::Role",
        "Properties": {
            "AssumeRolePolicyDocument": {
                "Version": "2012-10-17",
                "Statement": [{
                    "Effect": "Allow",
                    "Principal": {"Service": "lambda.amazonaws.com"},
                    "Action": "sts:AssumeRole",
                }],
            },
            "ManagedPolicyArns": [
                "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole",
            ],
            "Policies": [{
                "PolicyName": "StorageOrchestration",
                "PolicyDocument": {
                    "Version": "2012-10-17",
                    "Statement": storage_orchestrator_policy_statements,
                },
            }],
            "Tags": get_cost_tags(config) + get_iu_tags(),
        },
    }
    resources["StorageOrchestratorLambda"] = {
        "Type": "AWS::Lambda::Function",
        "Properties": {
            "FunctionName": f"{STACK_NAME}-storage-orchestrator",
            "Runtime": "python3.12",
            "Handler": "index.handler",
            "Timeout": 900,
            "MemorySize": 512,
            "Role": {"Fn::GetAtt": ["StorageOrchestratorLambdaRole", "Arn"]},
            "Environment": {
                "Variables": {
                    "TAG_KEY": "102307084ConfigEncoded",
                    "TAG_VALUE": config.encode(),
                    "GENERATOR_NODE_ROLE": "generator",
                    "EVALUATOR_NODE_ROLE": "evaluator",
                    "DATA_DEVICE_NAME": "/dev/xvdf",
                    "DATA_MOUNT_PATH": "/mnt/data",
                    "MERGE_MOUNT_PATH": "/mnt/merge-src",
                    **({"DATA_BUCKET_NAME": {"Ref": "DataBucket"}} if storage_type == "S3" else {}),
                    **({"DATA_BUCKET_PREFIX": {"Fn::Sub": "${Category}/"}} if storage_type == "S3" else {}),
                },
            },
            "Code": {"ZipFile": storage_orchestrator_code},
            "Tags": get_cost_tags(config) + get_iu_tags(),
        },
    }

    return resources
