import json
import math
from typing import Any

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pathlib import Path
from aws.state_machine import build_state_machine_definition

from aws.utils import EBS_IOPS_COST_PER_IOPS_MONTH, EFS_READ_COST_PER_GB, EFS_WRITE_COST_PER_GB, INSTANCE_HOURLY_RATE, PRICING_COST_MULT, STORAGE_COST_GB_MONTH, compute_parallelism
from aws.constants import EVALUATOR_IMAGE, GENERATOR_IMAGE, RESULTS_BUCKET_NAME, ROOT_VOLUME_SIZE, STACK_NAME
_LAMBDA_SRC_DIR = Path(__file__).parent / "lambda_src"

from entity.configuration_set_aws import ConfigurationSetAWS


_BYTES_PER_GIB = 1024 ** 3
_ESTIMATED_PNG_BYTES_PER_PIXEL = 1.5
_ESTIMATED_LABEL_BYTES_PER_IMAGE = 1024
_DATASET_METADATA_BYTES = 4 * 1024


def _estimate_dataset_size_gb(config: ConfigurationSetAWS) -> float:
    """Estimate dataset size from generated PNGs and YOLO label files."""
    resolution = config.get_resolution()
    num_images = config.get_num_generated_images()

    image_bytes = (
        num_images
        * resolution
        * resolution
        * _ESTIMATED_PNG_BYTES_PER_PIXEL
    )
    label_bytes = num_images * _ESTIMATED_LABEL_BYTES_PER_IMAGE
    total_bytes = image_bytes + label_bytes + _DATASET_METADATA_BYTES
    return total_bytes / _BYTES_PER_GIB


def _set_ebs_provisioned_storage(config: ConfigurationSetAWS, storage_type: str, storage_perf: str) -> tuple[float, str, int | None, float]:
        # ─── EBS volume config ──────────────────────────────────────────
    # The data volume is sized in Python before template generation from the
    # expected dataset payload only: generated PNGs + YOLO label files.
    # No extra headroom is added; only the AWS minimum size for the selected
    # EBS class is enforced.
    # For io2, AWS requires IOPS/size <= 1000, so min size = ceil(IOPS/1000)
    ebs_iops = 5000 if storage_perf == "Performance" else None
    ebs_min_size_gb = math.ceil(ebs_iops / 1000) if storage_perf == "Performance" else 1
    ebs_volume_size_gb = max(ebs_min_size_gb, math.ceil(_estimate_dataset_size_gb(config)) * 2)
    ebs_volume_type    = "io2" if storage_perf == "Performance" else "gp3"
    # io2: all provisioned IOPS are billed ($0.065/IOPS-month, no free baseline). Gp3 has a free baseline of 3000 IOPS, so no incremental cost in this codebase where provisioned IOPS never exceed 3000.
    ebs_iops_cost_month = (ebs_iops * EBS_IOPS_COST_PER_IOPS_MONTH) if ebs_iops else 0.0
    total_ebs_provisioned_gb = (ebs_volume_size_gb if storage_type == "EBS" else 0.0)
    return total_ebs_provisioned_gb, ebs_volume_type, ebs_iops, ebs_iops_cost_month, ebs_volume_size_gb


# ====================================================================== #
#  CloudFormation template generator                                       #
# ====================================================================== #

def config_to_cloudformation(
    config: ConfigurationSetAWS,
    generator_seed: int = 157,
    evaluator_seed: int = 42
) -> dict[str, Any]:
    """
    Genera un template CloudFormation completo a partire da un ConfigurationSet.

    Include:
    - ECS Cluster con capacity provider (On-Demand o Spot)
    - Auto Scaling Group con Launch Template per l'instance type scelto
    - ECS Task Definition separate per generator e evaluator
    - Storage: S3 bucket, EBS volume oppure EFS file system secondo storage_type
    - Step Functions state machine per orchestrazione, retry Spot, misurazione runtime
    - Lambda per raccolta metriche con riconciliazione finale del compute Spot
    - Lambda di teardown per stop task residui, pulizia bucket dati e stack deletion
    - IAM roles e policy necessarie
    """
    generator_instance_type = config.get_generator_instance_type()
    evaluator_instance_type = config.get_evaluator_instance_type()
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
    is_spot          = pricing_strategy == "Spot"
    generator_instance_count = parallelism["ec2_instances"]
    trainer_instance_count = 1

    # Cost allocation tag for budget tracking. ConfigEncoded is the unique run identifier.
    cost_tag_key   = "ConfigEncoded"
    cost_tag_value = config.encode()
    cost_tags = [
        {"Key": cost_tag_key, "Value": cost_tag_value},
    ]

    # Model parameters passed as environment variables to the container.
    # IMAGES_TO_GENERATE e TASK_INDEX vengono iniettati a runtime da Step Functions
    # (Map state) in modo che ogni task sappia esattamente quante immagini produrre.
    model_env = [
        {"Name": "NUM_INFERENCE_STEPS",            "Value": str(config.get_num_inference_steps())},
        {"Name": "RESOLUTION",                     "Value": str(config.get_resolution())},
        {"Name": "SCHEDULER",                      "Value": config.get_scheduler()},
        {"Name": "TOTAL_IMAGES",                   "Value": str(config.get_num_generated_images())},
        {"Name": "TOTAL_TASKS",                    "Value": str(parallelism["task_replicas"])},
        {"Name": "COMPUTE_UNITS",                  "Value": str(config.get_compute_units())},
        {"Name": "STORAGE_TYPE",                   "Value": storage_type},
        {"Name": "CATEGORY",                       "Value": {"Ref": "Category"}},
        {"Name": "CONFIG_ENCODED",                 "Value": config.encode()},
        {"Name": "BASE_SEED",                      "Value": generator_seed},
    ]
    # Storage endpoint: il container sa dove leggere/scrivere senza hardcoding.
    # S3 → nome del bucket (risolto da CloudFormation tramite Fn::Sub)
    # EBS/EFS → path di mount del filesystem nel container
    if storage_type == "S3":
        model_env.append({"Name": "DATA_BUCKET_NAME", "Value": {"Fn::Sub": "${DataBucket}"}})
    else:  # EBS
        model_env.append({"Name": "DATA_MOUNT_PATH", "Value": "/data"})

    # ─── EBS volume config ──────────────────────────────────────────
    total_ebs_provisioned_gb, ebs_volume_type, ebs_iops, ebs_iops_cost_month, ebs_volume_size_gb = _set_ebs_provisioned_storage(config, storage_type, storage_perf)

    def _build_user_data(node_role: str) -> str:
        lines = [
            "#!/bin/bash",
            "set -euxo pipefail",
            "echo ECS_CLUSTER=${ECSCluster} >> /etc/ecs/ecs.config",
            "echo ECS_ENABLE_GPU_SUPPORT=true >> /etc/ecs/ecs.config",
            f"echo 'ECS_INSTANCE_ATTRIBUTES={{\"nodeRole\":\"{node_role}\"}}' >> /etc/ecs/ecs.config",
        ]
        if storage_type == "EBS" and node_role == "generator":
            lines.extend([
                "mkdir -p /mnt/data",
                "ROOT_SOURCE=$(findmnt -n -o SOURCE / || true)",
                "ROOT_DISK=\"\"",
                "if [ -n \"$ROOT_SOURCE\" ]; then",
                "  ROOT_PARENT=$(lsblk -no PKNAME \"$ROOT_SOURCE\" 2>/dev/null || true)",
                "  if [ -n \"$ROOT_PARENT\" ]; then",
                "    ROOT_DISK=\"/dev/$ROOT_PARENT\"",
                "  else",
                "    ROOT_DISK=\"$ROOT_SOURCE\"",
                "  fi",
                "fi",
                "# Find the data device: prefer non-root disk, fallback to NVMe by-id if needed",
                "DATA_DEVICE=\"\"",
                "# Try classic device (e.g. /dev/xvdf)",
                "if [ -b /dev/xvdf ]; then DATA_DEVICE='/dev/xvdf'; fi",
                "# Try NVMe EBS by-id (for io2/NVMe)",
                "if [ -z \"$DATA_DEVICE\" ]; then",
                "  for DEV in /dev/disk/by-id/nvme-Amazon_Elastic_Block_Store_*; do",
                "    [ -e \"$DEV\" ] || continue",
                "    CANDIDATE=$(readlink -f \"$DEV\")",
                "    if [ \"$CANDIDATE\" != \"$ROOT_DISK\" ]; then DATA_DEVICE=\"$CANDIDATE\"; break; fi",
                "  done",
                "fi",
                "# Fallback: any non-root disk",
                "if [ -z \"$DATA_DEVICE\" ]; then",
                "  DATA_DEVICE=$(lsblk -nrpo NAME,TYPE | awk -v root=\"$ROOT_DISK\" '$2==\"disk\" && $1!=root {print $1; exit}')",
                "fi",
                "if [ -z \"$DATA_DEVICE\" ]; then",
                "  echo \"Unable to resolve generator data disk (root=$ROOT_DISK)\" >&2",
                "  lsblk -f >&2 || true",
                "  exit 1",
                "fi",
                "# If no filesystem, format ext4 (do NOT reformat if already present)",
                "if ! blkid -p -s TYPE -o value \"$DATA_DEVICE\" >/dev/null 2>&1; then",
                "  mkfs.ext4 -F \"$DATA_DEVICE\"",
                "fi",
                "mount \"$DATA_DEVICE\" /mnt/data",
                "chmod 777 /mnt/data",
            ])
        if storage_type == "EFS":
            lines.extend([
                "mkdir -p /mnt/data",
                "dnf install -y amazon-efs-utils || true",
                "mount -t efs -o tls ${EFSFileSystem}:/ /mnt/data",
                "chmod 777 /mnt/data",
            ])
        if storage_type == "S3" and node_role == "evaluator":
            lines.extend([
                "mkdir -p /mnt/data",
                "dnf install -y mount-s3 || true",
                "mkdir -p /mnt/data/${DataBucket}",
                "if ! mountpoint -q /mnt/data/${DataBucket}; then",
                "  mount-s3 ${DataBucket} /mnt/data/${DataBucket}",
                "fi",
                "chmod 777 /mnt/data",
            ])
        return "\n".join(lines) + "\n"

    def _build_launch_template(*, template_name: str, node_role: str) -> dict[str, Any]:
        block_devices = [{
            "DeviceName": "/dev/xvda",
            "Ebs": {
                "VolumeSize": ROOT_VOLUME_SIZE,
                "VolumeType": "gp3",
                "DeleteOnTermination": True,
            },
        }]
        if storage_type == "EBS" and node_role == "generator":
            block_devices.append({
                "DeviceName": "/dev/xvdf",
                "Ebs": {
                    "VolumeSize": ebs_volume_size_gb,
                    "VolumeType": ebs_volume_type,
                    "DeleteOnTermination": True,
                    **({"Iops": ebs_iops} if ebs_iops else {}),
                },
            })

        role_tags = cost_tags + [{"Key": "NodeRole", "Value": node_role}]
        return {
            "Type": "AWS::EC2::LaunchTemplate",
            "Properties": {
                "LaunchTemplateName": template_name,
                "LaunchTemplateData": {
                    "ImageId": {"Fn::Sub": (
                        "{{resolve:ssm:/aws/service/ecs/optimized-ami"
                        "/amazon-linux-2023/gpu/recommended/image_id}}"
                    )},
                    "InstanceType": generator_instance_type if node_role == "generator" else evaluator_instance_type,
                    "IamInstanceProfile": {"Arn": {"Fn::GetAtt": ["EC2InstanceProfile", "Arn"]}},
                    "SecurityGroupIds": [{"Ref": "SecurityGroup"}],
                    "BlockDeviceMappings": block_devices,
                    "TagSpecifications": [
                        {
                            "ResourceType": "instance",
                            "Tags": role_tags + [{"Key": "Name", "Value": f"{STACK_NAME}-{node_role}"}],
                        },
                        {
                            "ResourceType": "volume",
                            "Tags": role_tags,
                        },
                    ],
                    "UserData": {"Fn::Base64": {"Fn::Sub": _build_user_data(node_role)}},
                    **({"InstanceMarketOptions": {
                        "MarketType": "spot",
                        "SpotOptions": {
                            "SpotInstanceType": "one-time",
                            "InstanceInterruptionBehavior": "terminate",
                        },
                    }} if is_spot else {}),
                },
            },
        }

    def _build_auto_scaling_group(*, launch_template_ref: str, desired_capacity: int, node_role: str) -> dict[str, Any]:
        return {
            "Type": "AWS::AutoScaling::AutoScalingGroup",
            "Properties": {
                "MinSize": "0",
                "MaxSize": str(desired_capacity),
                "DesiredCapacity": "0",
                "VPCZoneIdentifier": [{"Ref": f"PipelineSubnet{s}"} for s in ("A", "B", "C", "D", "F")],
                "LaunchTemplate": {
                    "LaunchTemplateId": {"Ref": launch_template_ref},
                    "Version": {"Fn::GetAtt": [launch_template_ref, "LatestVersionNumber"]},
                },
                "NewInstancesProtectedFromScaleIn": True,
                "Tags": [
                    {
                        "Key": "Name",
                        "Value": f"{STACK_NAME}-{node_role}-instance",
                        "PropagateAtLaunch": True,
                    },
                    {
                        "Key": "NodeRole",
                        "Value": node_role,
                        "PropagateAtLaunch": True,
                    },
                    *[{**t, "PropagateAtLaunch": True} for t in cost_tags],
                ],
            },
        }

    # ─── Cost calculation constants for Lambda ──────────────────────
    generator_hourly_rate = INSTANCE_HOURLY_RATE[generator_instance_type]
    evaluator_hourly_rate = INSTANCE_HOURLY_RATE[evaluator_instance_type]
    pricing_mult  = PRICING_COST_MULT[pricing_strategy]
    storage_key   = (storage_type, storage_perf)
    storage_gb_mo = STORAGE_COST_GB_MONTH.get(storage_key, 0.023)

    template: dict[str, Any] = {
        "AWSTemplateFormatVersion": "2010-09-09",
        "Description": (
            f"Pipeline IaC - generator: {generator_instance_type}, evaluator: {evaluator_instance_type}, {pricing_strategy}, "
            f"{storage_tier}, {parallelism['task_replicas']} replica(s). "
            f"Generated from ConfigurationSet.encode() = {config.encode()}"
        ),
        "Parameters": {
            "GeneratorImage": {
                "Type": "String",
                "Default": GENERATOR_IMAGE,
            },
            "EvaluatorImage": {
                "Type": "String",
                "Default": EVALUATOR_IMAGE,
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
    resources["PipelineVPC"] = {
        "Type": "AWS::EC2::VPC",
        "Properties": {
            "CidrBlock": "10.0.0.0/16",
            "EnableDnsSupport": True,
            "EnableDnsHostnames": True,
            "Tags": [{"Key": "Name", "Value": f"{STACK_NAME}-vpc"}],
        },
    }
    # One subnet per AZ so the ASG can pick whichever AZ has capacity.
    _AZ_SUBNETS = [
        ("A", "us-east-1a", "10.0.1.0/24"),
        ("B", "us-east-1b", "10.0.2.0/24"),
        ("C", "us-east-1c", "10.0.3.0/24"),
        ("D", "us-east-1d", "10.0.4.0/24"),
        ("F", "us-east-1f", "10.0.5.0/24"),
    ]
    for _az_suffix, _az_name, _az_cidr in _AZ_SUBNETS:
        resources[f"PipelineSubnet{_az_suffix}"] = {
            "Type": "AWS::EC2::Subnet",
            "Properties": {
                "VpcId": {"Ref": "PipelineVPC"},
                "CidrBlock": _az_cidr,
                "MapPublicIpOnLaunch": True,
                "AvailabilityZone": _az_name,
                "Tags": [{"Key": "Name", "Value": f"{STACK_NAME}-subnet-{_az_name}"}],
            },
        }
    resources["InternetGateway"] = {
        "Type": "AWS::EC2::InternetGateway",
    }
    resources["AttachGateway"] = {
        "Type": "AWS::EC2::VPCGatewayAttachment",
        "Properties": {
            "VpcId": {"Ref": "PipelineVPC"},
            "InternetGatewayId": {"Ref": "InternetGateway"},
        },
    }
    resources["RouteTable"] = {
        "Type": "AWS::EC2::RouteTable",
        "Properties": {"VpcId": {"Ref": "PipelineVPC"}},
    }
    resources["PublicRoute"] = {
        "Type": "AWS::EC2::Route",
        "DependsOn": "AttachGateway",
        "Properties": {
            "RouteTableId": {"Ref": "RouteTable"},
            "DestinationCidrBlock": "0.0.0.0/0",
            "GatewayId": {"Ref": "InternetGateway"},
        },
    }
    for _az_suffix, _az_name, _az_cidr in _AZ_SUBNETS:
        resources[f"SubnetRouteTableAssociation{_az_suffix}"] = {
            "Type": "AWS::EC2::SubnetRouteTableAssociation",
            "Properties": {
                "SubnetId": {"Ref": f"PipelineSubnet{_az_suffix}"},
                "RouteTableId": {"Ref": "RouteTable"},
            },
        }
    resources["SecurityGroup"] = {
        "Type": "AWS::EC2::SecurityGroup",
        "Properties": {
            "GroupDescription": "Pipeline SG - egress only",
            "VpcId": {"Ref": "PipelineVPC"},
            "SecurityGroupEgress": [{
                "IpProtocol": "-1",
                "CidrIp": "0.0.0.0/0",
            }],
        },
    }
    if storage_type == "EFS":
        resources["EFSSecurityGroupIngress"] = {
            "Type": "AWS::EC2::SecurityGroupIngress",
            "Properties": {
                "GroupId": {"Ref": "SecurityGroup"},
                "IpProtocol": "tcp",
                "FromPort": 2049,
                "ToPort": 2049,
                "SourceSecurityGroupId": {"Ref": "SecurityGroup"},
                "Description": "Allow NFS traffic for EFS mounts",
            },
        }

    # ================================================================ #
    #  IAM – EC2 instance role (ECS agent + storage access)             #
    # ================================================================ #
    ec2_managed_policies = [
        "arn:aws:iam::aws:policy/service-role/AmazonEC2ContainerServiceforEC2Role",
        "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore",
    ]
    if storage_type == "S3":
        ec2_managed_policies.append("arn:aws:iam::aws:policy/AmazonS3FullAccess")

    resources["EC2InstanceRole"] = {
        "Type": "AWS::IAM::Role",
        "Properties": {
            "AssumeRolePolicyDocument": {
                "Version": "2012-10-17",
                "Statement": [{
                    "Effect": "Allow",
                    "Principal": {"Service": "ec2.amazonaws.com"},
                    "Action": "sts:AssumeRole",
                }],
            },
            "ManagedPolicyArns": ec2_managed_policies,
        },
    }
    resources["EC2InstanceProfile"] = {
        "Type": "AWS::IAM::InstanceProfile",
        "Properties": {"Roles": [{"Ref": "EC2InstanceRole"}]},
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
            "ManagedPolicyArns": [
                "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy",
            ],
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
        },
    }

    # ================================================================ #
    #  Storage resources                                                 #
    # ================================================================ #
    if storage_type == "S3":
        resources["DataBucket"] = {
            "Type": "AWS::S3::Bucket",
            "Properties": {
                "BucketName": {"Fn::Sub": f"{STACK_NAME.lower()}-data-${{AWS::AccountId}}"},
                "Tags": cost_tags,
            },
        }
    elif storage_type == "EFS":
        resources["EFSFileSystem"] = {
            "Type": "AWS::EFS::FileSystem",
            "Properties": {
                "Encrypted": True,
                "FileSystemTags": cost_tags + [{"Key": "Name", "Value": f"{STACK_NAME}-efs"}],
            },
        }
        for _az_suffix, _az_name, _az_cidr in _AZ_SUBNETS:
            resources[f"EFSMountTarget{_az_suffix}"] = {
                "Type": "AWS::EFS::MountTarget",
                "Properties": {
                    "FileSystemId": {"Ref": "EFSFileSystem"},
                    "SubnetId": {"Ref": f"PipelineSubnet{_az_suffix}"},
                    "SecurityGroups": [{"Ref": "SecurityGroup"}],
                },
            }

    # EBS is configured in role-specific launch templates and mounted by user data.
    generator_capacity_provider_name = f"{STACK_NAME}-generator-cp"
    evaluator_capacity_provider_name = f"{STACK_NAME}-trainer-evaluator-cp"

    resources["GeneratorLaunchTemplate"] = _build_launch_template(
        template_name=f"{STACK_NAME}-generator-lt",
        node_role="generator",
    )
    resources["TrainerEvaluatorLaunchTemplate"] = _build_launch_template(
        template_name=f"{STACK_NAME}-trainer-evaluator-lt",
        node_role="evaluator",
    )

    resources["GeneratorAutoScalingGroup"] = _build_auto_scaling_group(
        launch_template_ref="GeneratorLaunchTemplate",
        desired_capacity=generator_instance_count,
        node_role="generator",
    )
    resources["TrainerEvaluatorAutoScalingGroup"] = _build_auto_scaling_group(
        launch_template_ref="TrainerEvaluatorLaunchTemplate",
        desired_capacity=trainer_instance_count,
        node_role="evaluator",
    )

    resources["ECSCluster"] = {
        "Type": "AWS::ECS::Cluster",
        "Properties": {
            "ClusterName": f"{STACK_NAME}-cluster",
            "Tags": cost_tags,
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
        "Image": {"Ref": "GeneratorImage"},
        "Essential": True,
        "Memory": 12288,
        "Environment": model_env,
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
        {"Name": "CATEGORY",        "Value": {"Ref": "Category"}},
        {"Name": "CONFIG_ENCODED",  "Value": config.encode()},
        {"Name": "RESULTS_BUCKET",  "Value": {"Ref": "ResultsBucketName"}},
        {"Name": "SPLIT_SEED",      "Value": evaluator_seed},
        {"Name": "TOTAL_IMAGES",    "Value": str(config.get_num_generated_images())},
        {"Name": "RESOLUTION",      "Value": str(config.get_resolution())},
    ]
    if storage_type == "S3":
        evaluator_env.append({"Name": "DATA_BUCKET_NAME", "Value": {"Fn::Sub": "${DataBucket}"}})
        evaluator_env.append({"Name": "DATA_MOUNT_PATH", "Value": "/data"})
    else:
        evaluator_env.append({"Name": "DATA_MOUNT_PATH", "Value": "/data"})

    evaluator_container: dict[str, Any] = {
        "Name": "evaluator",
        "Image": {"Ref": "EvaluatorImage"},
        "Essential": True,
        "Memory": 12288,
        "Environment": evaluator_env,
        "ResourceRequirements": [{
            "Type": "GPU",
            "Value": str(min(1, ConfigurationSetAWS._GPU_PER_INSTANCE[evaluator_instance_type])),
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
            "Cpu": str(ConfigurationSetAWS._VCPU_PER_INSTANCE[generator_instance_type] * 1024),
            "ContainerDefinitions": [generator_container],
            **({"Volumes": [shared_data_volume]} if generator_needs_data_mount else {}),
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
            "Cpu": str(ConfigurationSetAWS._VCPU_PER_INSTANCE[evaluator_instance_type] * 1024),
            "ContainerDefinitions": [evaluator_container],
            **({"Volumes": [shared_data_volume]} if evaluator_needs_data_mount else {}),
        },
    }

    # ================================================================ #
    #  CloudWatch Log Group                                              #
    # ================================================================ #
    resources["LogGroup"] = {
        "Type": "AWS::Logs::LogGroup",
        "Properties": {
            "LogGroupName": f"/ecs/{STACK_NAME}-pipeline",
            "RetentionInDays": 30,
        },
    }

    # ================================================================ #
    #  Lambda – Metrics collector & cost calculator                      #
    # ================================================================ #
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
                    "TAG_KEY":                  cost_tag_key,
                    "TAG_VALUE":                cost_tag_value,
                    "GENERATOR_HOURLY_RATE":    str(generator_hourly_rate),
                    "EVALUATOR_HOURLY_RATE":    str(evaluator_hourly_rate),
                    "PRICING_MULT":             str(pricing_mult),
                    "STORAGE_GB_MONTH":         str(storage_gb_mo),
                    "GENERATOR_INSTANCE_TYPE":  generator_instance_type,
                    "EVALUATOR_INSTANCE_TYPE":  evaluator_instance_type,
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
        },
    }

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
                    "Statement": [{
                        "Effect": "Allow",
                        "Action": [
                            "ecs:ListContainerInstances",
                            "ecs:DescribeContainerInstances",
                            "autoscaling:SetInstanceProtection",
                        ],
                        "Resource": "*",
                    }],
                },
            }],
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
        },
    }

    teardown_lambda_code = (_LAMBDA_SRC_DIR / "teardown_handler.py").read_text()
    teardown_function_name = f"{STACK_NAME}-teardown"
    teardown_policy_statements: list[dict[str, Any]] = [
        {
            "Effect": "Allow",
            "Action": ["ecs:ListTasks", "ecs:StopTask"],
            "Resource": "*",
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
                "Action": ["ec2:DescribeVolumes", "ec2:DeleteVolume"],
                "Resource": "*",
            },
        ])
    elif storage_type == "EFS":
        teardown_policy_statements.extend([
            {
                "Effect": "Allow",
                "Action": [
                    "elasticfilesystem:DescribeFileSystems",
                    "elasticfilesystem:DescribeMountTargets",
                    "elasticfilesystem:DeleteMountTarget",
                    "elasticfilesystem:DeleteFileSystem",
                    "elasticfilesystem:ListTagsForResource",
                ],
                "Resource": "*",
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
        },
    }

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
                    "ssm:SendCommand",
                    "ssm:GetCommandInvocation",
                    "ssm:ListCommandInvocations",
                ],
                "Resource": "*",
            },
        ])
    if storage_type == "EBS":
        storage_orchestrator_policy_statements.extend([
            {
                "Effect": "Allow",
                "Action": [
                    "ec2:AttachVolume",
                    "ec2:DetachVolume",
                    "ec2:DeleteVolume",
                ],
                "Resource": "*",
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
                    "TAG_KEY": cost_tag_key,
                    "TAG_VALUE": cost_tag_value,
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
        },
    }

    # ...existing code...

    # ================================================================ #
    #  Step Functions IAM Role                                           #
    # ================================================================ #
    lambda_invoke_resources: list[Any] = [
        {"Fn::GetAtt": ["MetricsLambda", "Arn"]},
        {"Fn::GetAtt": ["TeardownLambda", "Arn"]},
        {"Fn::GetAtt": ["ScaleInHandlerLambda", "Arn"]},
        {"Fn::GetAtt": ["StorageOrchestratorLambda", "Arn"]},
    ]

    resources["StepFunctionsRole"] = {
        "Type": "AWS::IAM::Role",
        "Properties": {
            "AssumeRolePolicyDocument": {
                "Version": "2012-10-17",
                "Statement": [{
                    "Effect": "Allow",
                    "Principal": {"Service": "states.amazonaws.com"},
                    "Action": "sts:AssumeRole",
                }],
            },
            "Policies": [{
                "PolicyName": "StepFnExecPolicy",
                "PolicyDocument": {
                    "Version": "2012-10-17",
                    "Statement": [
                        {
                            "Effect": "Allow",
                            "Action": ["autoscaling:UpdateAutoScalingGroup"],
                            "Resource": "*",
                        },
                        {
                            "Effect": "Allow",
                            "Action": ["ec2:DescribeInstances"],
                            "Resource": "*",
                        },
                        {
                            "Effect": "Allow",
                            "Action": [
                                "ecs:RunTask",
                                "ecs:StopTask",
                                "ecs:DescribeTasks",
                                "ecs:DescribeClusters",
                                "ecs:ListContainerInstances",
                                "ecs:DescribeContainerInstances",
                                "iam:PassRole",
                            ],
                            "Resource": "*",
                        },
                        {
                            "Effect": "Allow",
                            "Action": ["lambda:InvokeFunction"],
                            "Resource": lambda_invoke_resources,
                        },
                        {
                            "Effect": "Allow",
                            "Action": [
                                "events:PutTargets",
                                "events:PutRule",
                                "events:DescribeRule",
                            ],
                            "Resource": "*",
                        },
                    ],
                },
            }],
        },
    }

    # ================================================================ #
    #  Step Functions State Machine                                      #
    # ================================================================ #
    state_machine_def = build_state_machine_definition(
        config=config,
        parallelism=parallelism,
        is_spot=is_spot,
        storage_type=storage_type,
        generator_capacity_provider_name=generator_capacity_provider_name,
        evaluator_capacity_provider_name=evaluator_capacity_provider_name,
        generator_instance_count=generator_instance_count,
        trainer_instance_count=trainer_instance_count,
    )
    resources["PipelineStateMachine"] = {
        "Type": "AWS::StepFunctions::StateMachine",
        "Properties": {
            "StateMachineName": f"{STACK_NAME}-pipeline",
            "RoleArn": {"Fn::GetAtt": ["StepFunctionsRole", "Arn"]},
            "DefinitionString": {"Fn::Sub": json.dumps(state_machine_def, indent=2)},
        },
    }

    # ================================================================ #
    #  Outputs                                                           #
    # ================================================================ #
    outputs["StateMachineArn"] = {
        "Value": {"Ref": "PipelineStateMachine"},
    }
    outputs["ClusterName"] = {
        "Value": {"Ref": "ECSCluster"},
    }
    outputs["ConfigEncoded"] = {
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
        num_inference_steps=25,
        resolution=512,
        scheduler=0,
        num_generated_images=500,
        generator_instance_type=3,
        evaluator_instance_type=0,
        pricing_strategy=0,
        compute_units=2,
        storage_type=0
    )

    template = config_to_cloudformation(sample, generator_seed=157, evaluator_seed=42)
    config_encoded = sample.encode()
    output_dir = Path(__file__).parent / "configurations"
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
    print(f"Generator image: {GENERATOR_IMAGE}")
    print(f"Evaluator image: {EVALUATOR_IMAGE}")
    print(f"Budget threshold: $1.00")