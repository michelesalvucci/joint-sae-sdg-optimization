import json
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).parent.parent.parent))
from entity.configuration_set_aws import ConfigurationSetAWS
from aws.constants import STACK_NAME
from aws.resources.state_machine import build_state_machine_definition
from aws.resources.tags import get_cost_tags, get_iu_tags


def config_to_pipeline(resources: dict, config: ConfigurationSetAWS,
    parallelism: dict[str, int],
    storage_type: str,
    generator_capacity_provider_name: str,
    evaluator_capacity_provider_name: str,
    generator_instance_count: int,
    trainer_instance_count: int,
) -> dict:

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
                            "Resource": [
                                {"Fn::Sub": "arn:aws:autoscaling:${AWS::Region}:${AWS::AccountId}:autoScalingGroup:*:autoScalingGroupName/${GeneratorAutoScalingGroup}"},
                                {"Fn::Sub": "arn:aws:autoscaling:${AWS::Region}:${AWS::AccountId}:autoScalingGroup:*:autoScalingGroupName/${TrainerEvaluatorAutoScalingGroup}"},
                            ],
                        },
                        {
                            "Effect": "Allow",
                            "Action": ["ec2:DescribeInstances"],
                            "Resource": "*",
                        },
                        {
                            "Effect": "Allow",
                            "Action": ["ecs:RunTask"],
                            "Resource": [
                                {"Ref": "GeneratorTask"},
                                {"Ref": "TrainerEvaluatorTask"},
                            ],
                            "Condition": {
                                "ArnEquals": {
                                    "ecs:cluster": {"Fn::GetAtt": ["ECSCluster", "Arn"]},
                                },
                            },
                        },
                        {
                            "Effect": "Allow",
                            "Action": ["ecs:StopTask", "ecs:DescribeTasks"],
                            "Resource": {"Fn::Sub": "arn:aws:ecs:${AWS::Region}:${AWS::AccountId}:task/${ECSCluster}/*"},
                        },
                        {
                            "Effect": "Allow",
                            "Action": [
                                "ecs:DescribeClusters",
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
                            "Action": ["iam:PassRole"],
                            "Resource": [
                                {"Fn::GetAtt": ["ECSTaskExecutionRole", "Arn"]},
                                {"Fn::GetAtt": ["ECSTaskRole", "Arn"]},
                            ],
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
                            "Resource": {"Fn::Sub": "arn:aws:events:${AWS::Region}:${AWS::AccountId}:rule/StepFunctions*"},
                        },
                    ],
                },
            }],
            "Tags": get_cost_tags(config) + get_iu_tags(),
        },
    }

    # ================================================================ #
    #  Step Functions State Machine                                      #
    # ================================================================ #
    state_machine_def = build_state_machine_definition(
        config=config,
        parallelism=parallelism,
        is_spot=config.get_pricing_strategy() == "Spot",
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
            "Tags": get_cost_tags(config) + get_iu_tags(),
        },
    }

    return resources
