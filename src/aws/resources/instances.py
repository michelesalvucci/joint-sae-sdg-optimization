import sys
from pathlib import Path
from typing import Any


sys.path.append(str(Path(__file__).parent.parent.parent))
from entity.configuration_set_aws import ConfigurationSetAWS
from aws.constants import ROOT_VOLUME_SIZE, STACK_NAME
from aws.resources.tags import get_cost_tags, get_iu_tags
from aws.resources.storage import build_user_data, set_ebs_provisioned_storage


def config_to_instances(resources: dict, config: ConfigurationSetAWS,
    storage_type: str,
    storage_perf: str,
    generator_instance_count: int,
    trainer_instance_count: int,
    ecr_repository_arns: list[str],
) -> dict:
    ec2_managed_policies = [
        "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore",
    ]
    # Scoped inline policies for the EC2 instance role (no broad managed policies).
    ec2_instance_policies: list[dict] = [{
        "PolicyName": "ECSAgentAccess",
        "PolicyDocument": {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Effect": "Allow",
                    "Action": [
                        "ecs:CreateCluster",
                        "ecs:DeregisterContainerInstance",
                        "ecs:DiscoverPollEndpoint",
                        "ecs:Poll",
                        "ecs:RegisterContainerInstance",
                        "ecs:StartTelemetrySession",
                        "ecs:Submit*",
                    ],
                    "Resource": "*",
                },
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
            ],
        },
    }]
    if storage_type == "S3":
        ec2_instance_policies.append({
            "PolicyName": "DataBucketAccess",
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

    # Results bucket
    ec2_instance_policies.append({
        "PolicyName": "ResultsBucketAccess",
        "PolicyDocument": {
            "Version": "2012-10-17",
            "Statement": [{
                "Effect": "Allow",
                "Action": ["s3:GetObject", "s3:PutObject", "s3:ListBucket", "s3:DeleteObject"],
                "Resource": [
                    {"Fn::Sub": "arn:aws:s3:::${ResultsBucketName}"},
                    {"Fn::Sub": "arn:aws:s3:::${ResultsBucketName}/*"},
                ],
            }],
        },
    })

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
            **({"Policies": ec2_instance_policies} if ec2_instance_policies else {}),
            "Tags": get_cost_tags(config) + get_iu_tags(),
        },
    }
    resources["EC2InstanceProfile"] = {
        "Type": "AWS::IAM::InstanceProfile",
        "Properties": {"Roles": [{"Ref": "EC2InstanceRole"}]},
    }

    resources["GeneratorLaunchTemplate"] = _build_launch_template(
        config,
        storage_type,
        storage_perf,
        template_name=f"{STACK_NAME}-generator-lt",
        node_role="generator",
    )
    resources["TrainerEvaluatorLaunchTemplate"] = _build_launch_template(
        config,
        storage_type,
        storage_perf,
        template_name=f"{STACK_NAME}-trainer-evaluator-lt",
        node_role="evaluator",
    )

    resources["GeneratorAutoScalingGroup"] = _build_auto_scaling_group(
        config,
        launch_template_ref="GeneratorLaunchTemplate",
        desired_capacity=generator_instance_count,
        node_role="generator",
    )
    resources["TrainerEvaluatorAutoScalingGroup"] = _build_auto_scaling_group(
        config,
        launch_template_ref="TrainerEvaluatorLaunchTemplate",
        desired_capacity=trainer_instance_count,
        node_role="evaluator",
    )

    return resources


def _build_launch_template(config: ConfigurationSetAWS, storage_type: str, storage_perf: str, template_name: str, node_role: str) -> dict[str, Any]:
    # ─── EBS volume config ──────────────────────────────────────────
    total_ebs_provisioned_gb, ebs_volume_type, ebs_iops, ebs_iops_cost_month, ebs_volume_size_gb = set_ebs_provisioned_storage(config, storage_type, storage_perf)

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

    role_tags = get_cost_tags(config) + get_iu_tags() + [{"Key": "NodeRole", "Value": node_role}]
    return {
        "Type": "AWS::EC2::LaunchTemplate",
        "Properties": {
            "LaunchTemplateName": template_name,
            "LaunchTemplateData": {
                "ImageId": {"Fn::Sub": (
                    "{{resolve:ssm:/aws/service/ecs/optimized-ami"
                    "/amazon-linux-2023/gpu/recommended/image_id}}"
                )},
                "InstanceType": config.get_generator_instance_type() if node_role == "generator" else config.get_evaluator_instance_type(),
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
                "UserData": {"Fn::Base64": {"Fn::Sub": build_user_data(node_role, storage_type)}},
                **({"InstanceMarketOptions": {
                    "MarketType": "spot",
                    "SpotOptions": {
                        "SpotInstanceType": "one-time",
                        "InstanceInterruptionBehavior": "terminate",
                    },
                }} if config.get_pricing_strategy() == "Spot" else {}),
            },
        },
    }

def _build_auto_scaling_group(config: ConfigurationSetAWS, launch_template_ref: str, desired_capacity: int, node_role: str) -> dict[str, Any]:
    return {
        "Type": "AWS::AutoScaling::AutoScalingGroup",
        "Properties": {
            "MinSize": "0",
            "MaxSize": str(desired_capacity),
            "DesiredCapacity": "0",
            "VPCZoneIdentifier": [{"Ref": f"PipelineSubnet{s}"} for s in ("A", "B", "C")],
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
                *[{**t, "PropagateAtLaunch": True} for t in get_cost_tags(config)],
                *[{**t, "PropagateAtLaunch": True} for t in get_iu_tags()],
            ],
        },
    }

