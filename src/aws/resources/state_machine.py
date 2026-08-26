"""
Step Function State Machine Definition
"""
from typing import Any

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from entity.aws_sdg_configuration_set import AwsSdgConfigurationSet


def build_state_machine_definition(
    config: AwsSdgConfigurationSet,
    parallelism: dict[str, Any],
    storage_type: str,
    generator_capacity_provider_name: str,
    evaluator_capacity_provider_name: str,
    generator_instance_count: int,
    trainer_instance_count: int,
) -> dict[str, Any]:

    generator_ready_index = generator_instance_count - 1
    evaluator_ready_index = trainer_instance_count - 1
    requires_evaluator_same_az = storage_type == "EBS" and config.get_compute_units() == 1

    generator_run_task_params: dict[str, Any] = {
        "Cluster": "${ECSCluster}",
        "TaskDefinition": "${GeneratorTask}",
        "Group": "generator",
        "CapacityProviderStrategy": [{
            "CapacityProvider": generator_capacity_provider_name,
            "Weight": 1,
        }],
        "PlacementConstraints": [{
            "Type": "distinctInstance",
        }],
        "PlacementStrategy": [{
            "Type": "spread",
            "Field": "instanceId",
        }],
        "PropagateTags": "TASK_DEFINITION",
        "Overrides": {
            "ContainerOverrides": [
                {
                    "Name": "generator",
                    "Environment": [
                        {"Name": "EXECUTION_ID", "Value.$": "$$.Execution.Id"},
                        {"Name": "CONFIG_ENCODED", "Value": config.encode()},
                        {"Name": "IMAGES_TO_GENERATE", "Value.$": "States.Format('{}', $.images_to_generate)"},
                        {"Name": "TASK_INDEX", "Value.$": "States.Format('{}', $.task_index)"},
                        {"Name": "TOTAL_TASKS", "Value": str(parallelism["task_replicas"])},
                    ],
                },
            ],
        },
    }

    trainer_evaluator_run_task_params: dict[str, Any] = {
        "Cluster": "${ECSCluster}",
        "TaskDefinition": "${TrainerEvaluatorTask}",
        "Group": "trainer-evaluator",
        "CapacityProviderStrategy": [{
            "CapacityProvider": evaluator_capacity_provider_name,
            "Weight": 1,
        }],
        "PropagateTags": "TASK_DEFINITION",
        "Overrides": {
            "ContainerOverrides": [{
                "Name": "evaluator",
                "Environment": [
                    {"Name": "EXECUTION_ID", "Value.$": "$$.Execution.Id"},
                ],
            }],
        },
    }

    # ─── Inner state machine (eseguito per ciascun task) ───────────
    run_single_task: dict[str, Any] = {
        "Type": "Task",
        "Resource": "arn:aws:states:::ecs:runTask.sync",
        "Parameters": generator_run_task_params,
        "ResultPath": "$.task_result",
        "TimeoutSeconds": 14400,  # 4h max
        "Retry": [
            {
                "ErrorEquals": [
                    "ECS.AmazonECSException",
                    "ECS.InvalidParameterException",
                    "States.TaskFailed",
                ],
                "IntervalSeconds": 20,
                "MaxAttempts": 8,
                "BackoffRate": 1.5,
            },
            {
                "ErrorEquals": ["ECS.ServiceException"],
                "IntervalSeconds": 30,
                "MaxAttempts": 3,
                "BackoffRate": 2.0,
            },
        ],
        "End": True,
    }

    # Map iterator definition (stati interni al Map)
    iterator_states: dict[str, Any] = {
        "InitTaskRetry": {
            "Type": "Pass",
            "Parameters": {
                "task_index.$": "$.task_index",
                "images_to_generate.$": "$.images_to_generate"
            },
            "Next": "RunSingleTask",
        },
        "RunSingleTask": run_single_task,
    }

    # ─── Top-level states ──────────────────────────────────────────
    task_assignments = parallelism["task_assignments"]

    collect_metrics_parameters: dict[str, Any] = {
        "execution_id.$": "$$.Execution.Id",
        "start_ts.$": "$.start_ts",
        "config_encoded.$": "$.config_encoded",
        "interruption_timestamps.$": "$.interruption_timestamps",
        "task_assignments": task_assignments,
        "generator_start_ts.$": "$.generator_start.ts",
        "generator_end_ts.$": "$.generator_end.ts",
        "evaluator_start_ts.$": "$.evaluator_start.ts",
        "evaluator_end_ts.$": "$.evaluator_end.ts"
    }
    if storage_type == "S3":
        collect_metrics_parameters["s3_dataset_size_bytes.$"] = "$.storage_measurement.dataset_size_bytes"
    if storage_type == "EFS":
        collect_metrics_parameters["efs_dataset_size_bytes.$"] = "$.storage_measurement.dataset_size_bytes"
        collect_metrics_parameters["efs_read_bytes.$"] = "$.storage_measurement.efs_read_bytes"
        collect_metrics_parameters["efs_write_bytes.$"] = "$.storage_measurement.efs_write_bytes"

    states: dict[str, Any] = {
        "RecordStartTime": {
            "Type": "Pass",
            "Parameters": {
                "start_ts.$": "$$.Execution.StartTime",
                "config_encoded": config.encode(),
                "interruption_timestamps": [],
                "task_assignments": task_assignments
            },
            "Next": "ScaleUpGeneratorASG",
        },
        "ScaleUpGeneratorASG": {
            "Type": "Task",
            "Resource": "arn:aws:states:::aws-sdk:autoscaling:updateAutoScalingGroup",
            "Parameters": {
                "AutoScalingGroupName": "${GeneratorAutoScalingGroup}",
                "DesiredCapacity": generator_instance_count,
            },
            "ResultPath": None,
            "Next": "WaitForGeneratorClusterInstances",
        },

        "WaitForGeneratorClusterInstances": {
            "Type": "Wait",
            "Seconds": 60,
            "Next": "CheckGeneratorInstances",
        },
        "CheckGeneratorInstances": {
            "Type": "Task",
            "Resource": "arn:aws:states:::aws-sdk:ecs:listContainerInstances",
            "Parameters": {
                "Cluster": "${ECSCluster}",
                "Filter": "attribute:nodeRole == generator",
                "Status": "ACTIVE",
            },
            "ResultPath": "$.generator_cluster_status",
            "Next": "AreGeneratorInstancesReady",
        },
        "AreGeneratorInstancesReady": {
            "Type": "Choice",
            "Choices": [
                {
                    "Variable": f"$.generator_cluster_status.ContainerInstanceArns[{generator_ready_index}]",
                    "IsPresent": True,
                    "Next": "CheckGeneratorInstancesRegistered"
                }
            ],
            "Default": "WaitForGeneratorClusterInstances"
        },
        "CheckGeneratorInstancesRegistered": {
            "Type": "Task",
            "Resource": "arn:aws:states:::aws-sdk:ecs:describeContainerInstances",
            "Parameters": {
                "Cluster": "${ECSCluster}",
                "ContainerInstances.$": "$.generator_cluster_status.ContainerInstanceArns"
            },
            "ResultPath": "$.generator_instances_desc",
            "Next": "WaitForGeneratorPlacementReadiness" if storage_type == "EFS" else "RecordGeneratorStart",
        },
        "WaitForGeneratorPlacementReadiness": {
            "Type": "Wait",
            "Seconds": 45,
            "Next": "RecordGeneratorStart",
        },

        "RecordGeneratorStart": {
            "Type": "Pass",
            "Parameters": {"ts.$": "$$.State.EnteredTime"},
            "ResultPath": "$.generator_start",
            "Next": "DistributeGenerationTasks",
        },

        "DistributeGenerationTasks": {
            "Type": "Map",
            "ItemsPath": "$.task_assignments",
            "MaxConcurrency": parallelism["task_replicas"],
            "Iterator": {
                "StartAt": "InitTaskRetry",
                "States": iterator_states,
            },
            "ResultPath": "$.map_results",
            "Next": "MergeGeneratedData" if storage_type == "EBS" else "ScaleUpEvaluatorASG",
        },

        "ScaleUpEvaluatorASG": {
            "Type": "Task",
            "Resource": "arn:aws:states:::aws-sdk:autoscaling:updateAutoScalingGroup",
            "Parameters": {
                "AutoScalingGroupName": "${TrainerEvaluatorAutoScalingGroup}",
                "DesiredCapacity": trainer_instance_count,
            },
            "ResultPath": None,
            "Next": "RemoveGeneratorScaleInProtection",
        },

        "RemoveGeneratorScaleInProtection": {
            "Type": "Task",
            "Resource": "${ScaleInHandlerLambda.Arn}",
            "Parameters": {
                "node_role": "generator",
                "asg_name": "${GeneratorAutoScalingGroup}",
            },
            "ResultPath": None,
            "Next": "ScaleDownGeneratorASG",
        },


        "ScaleDownGeneratorASG": {
            "Type": "Task",
            "Resource": "arn:aws:states:::aws-sdk:autoscaling:updateAutoScalingGroup",
            "Parameters": {
                "AutoScalingGroupName": "${GeneratorAutoScalingGroup}",
                "DesiredCapacity": 0,
            },
            "ResultPath": None,
            "Next": "RecordGeneratorEnd",
        },

        "RecordGeneratorEnd": {
            "Type": "Pass",
            "Parameters": {"ts.$": "$$.State.EnteredTime"},
            "ResultPath": "$.generator_end",
            "Next": "WaitForEvaluatorClusterInstances",
        },

        "WaitForEvaluatorClusterInstances": {
            "Type": "Wait",
            "Seconds": 30,
            "Next": "CheckEvaluatorInstances",
        },

        "CheckEvaluatorInstances": {
            "Type": "Task",
            "Resource": "arn:aws:states:::aws-sdk:ecs:listContainerInstances",
            "Parameters": {
                "Cluster": "${ECSCluster}",
                "Filter": "attribute:nodeRole == evaluator",
                "Status": "ACTIVE",
            },
            "ResultPath": "$.evaluator_cluster_status",
            "Next": "AreEvaluatorInstancesReady",
        },

        "AreEvaluatorInstancesReady": {
            "Type": "Choice",
            "Choices": [
                {
                    "Variable": f"$.evaluator_cluster_status.ContainerInstanceArns[{evaluator_ready_index}]",
                    "IsPresent": True,
                    "Next": "CheckEvaluatorInstancesRegistered"
                }
            ],
            "Default": "WaitForEvaluatorClusterInstances"
        },
        "CheckEvaluatorInstancesRegistered": {
            "Type": "Task",
            "Resource": "arn:aws:states:::aws-sdk:ecs:describeContainerInstances",
            "Parameters": {
                "Cluster": "${ECSCluster}",
                "ContainerInstances.$": "$.evaluator_cluster_status.ContainerInstanceArns"
            },
            "ResultPath": "$.evaluator_instances_desc",
            "Next": "RecordEvaluatorStart",
        },

        "RecordEvaluatorStart": {
            "Type": "Pass",
            "Parameters": {"ts.$": "$$.State.EnteredTime"},
            "ResultPath": "$.evaluator_start",
            "Next": "RunTrainerEvaluator",
        },

        "RunTrainerEvaluator": {
            "Type": "Task",
            "Resource": "arn:aws:states:::ecs:runTask.sync",
            "Parameters": trainer_evaluator_run_task_params,
            "ResultPath": "$.evaluation_task_result",
            "TimeoutSeconds": 14400,
            "Next": "MeasureDatasetSizeEFS" if storage_type == "EFS" else "RemoveEvaluatorScaleInProtection",
        },

        "MeasureDatasetSizeEFS": {
            "Type": "Task",
            "Resource": "${StorageOrchestratorLambda.Arn}",
            "Parameters": {
                "action": "measure_filesystem_dataset"
            },
            "ResultPath": "$.storage_measurement",
            "Next": "RemoveEvaluatorScaleInProtection",
        },

        "RemoveEvaluatorScaleInProtection": {
            "Type": "Task",
            "Resource": "${ScaleInHandlerLambda.Arn}",
            "Parameters": {
                "node_role": "evaluator",
                "asg_name": "${TrainerEvaluatorAutoScalingGroup}",
            },
            "ResultPath": None,
            "Next": "ScaleDownEvaluatorASG",
        },


        "ScaleDownEvaluatorASG": {
            "Type": "Task",
            "Resource": "arn:aws:states:::aws-sdk:autoscaling:updateAutoScalingGroup",
            "Parameters": {
                "AutoScalingGroupName": "${TrainerEvaluatorAutoScalingGroup}",
                "DesiredCapacity": 0,
            },
            "ResultPath": None,
            "Next": "RecordEvaluatorEnd",
        },

        "RecordEvaluatorEnd": {
            "Type": "Pass",
            "Parameters": {"ts.$": "$$.State.EnteredTime"},
            "ResultPath": "$.evaluator_end",
            "Next": "MeasureDatasetSize" if storage_type == "S3" else "CollectMetrics",
        },

        "MeasureDatasetSize": {
            "Type": "Task",
            "Resource": "${StorageOrchestratorLambda.Arn}",
            "Parameters": {
                "action": "measure_s3_dataset"
            },
            "ResultPath": "$.storage_measurement",
            "Next": "CollectMetrics",
        },

        "CollectMetrics": {
            "Type": "Task",
            "Resource": "${MetricsLambda.Arn}",
            "Parameters": collect_metrics_parameters,
            "ResultPath": "$.metrics",
            "Next": "TeardownResources",
        },

        "TeardownResources": {
            "Type": "Task",
            "Resource": "${TeardownLambda.Arn}",
            "Parameters": {
                "action": "prepare_stack_deletion",
                "reason": "pipeline_succeeded",
                "config_encoded.$": "$.config_encoded",
            },
            "ResultPath": "$.teardown",
            "Next": "Done",
        },

        "Done": {
            "Type": "Succeed",
        },
    }

    if storage_type == "EBS":
        # After generator tasks, bring up evaluator instance, wait for readiness, then merge, then run evaluator.
        # For EBS + single compute unit, pin evaluator ASG subnet to the generator subnet discovered at runtime.
        if requires_evaluator_same_az:
            states["ResolveGeneratorInstanceSubnet"] = {
                "Type": "Task",
                "Resource": "arn:aws:states:::aws-sdk:ec2:describeInstances",
                "Parameters": {
                    "InstanceIds.$": "States.Array($.generator_instances_desc.ContainerInstances[0].Ec2InstanceId)",
                },
                "ResultPath": "$.generator_instance_ec2",
                "Next": "ScaleUpEvaluatorASG",
            }

        states["ScaleUpEvaluatorASG"] = {
            "Type": "Task",
            "Resource": "arn:aws:states:::aws-sdk:autoscaling:updateAutoScalingGroup",
            "Parameters": {
                "AutoScalingGroupName": "${TrainerEvaluatorAutoScalingGroup}",
                "DesiredCapacity": trainer_instance_count,
                **(
                    {
                        "VpcZoneIdentifier.$": "$.generator_instance_ec2.Reservations[0].Instances[0].SubnetId",
                    }
                    if requires_evaluator_same_az
                    else {}
                ),
            },
            "ResultPath": None,
            "Next": "WaitForEvaluatorClusterInstancesForMerge",
        }

        states["WaitForEvaluatorClusterInstancesForMerge"] = {
            "Type": "Wait",
            "Seconds": 30,
            "Next": "CheckEvaluatorInstancesForMerge",
        }

        states["CheckEvaluatorInstancesForMerge"] = {
            "Type": "Task",
            "Resource": "arn:aws:states:::aws-sdk:ecs:listContainerInstances",
            "Parameters": {
                "Cluster": "${ECSCluster}",
                "Filter": "attribute:nodeRole == evaluator",
                "Status": "ACTIVE",
            },
            "ResultPath": "$.evaluator_cluster_status_for_merge",
            "Next": "AreEvaluatorInstancesReadyForMerge",
        }

        states["AreEvaluatorInstancesReadyForMerge"] = {
            "Type": "Choice",
            "Choices": [{
                "Variable": f"$.evaluator_cluster_status_for_merge.ContainerInstanceArns[{evaluator_ready_index}]",
                "IsPresent": True,
                "Next": "MergeGeneratedData",
            }],
            "Default": "WaitForEvaluatorClusterInstancesForMerge"
        }

        states["MergeGeneratedData"] = {
            "Type": "Task",
            "Resource": "${StorageOrchestratorLambda.Arn}",
            "Parameters": {
                "action": "merge_ebs_volumes",
                "config_encoded": config.encode(),
            },
            "ResultPath": "$.storage_orchestration",
            "Next": "RemoveGeneratorScaleInProtection",
        }

        states["DistributeGenerationTasks"]["Next"] = (
            "ResolveGeneratorInstanceSubnet"
            if requires_evaluator_same_az
            else "ScaleUpEvaluatorASG"
        )

    # Keep only storage-measurement states that can actually be reached in this definition.
    if storage_type != "EFS":
        states.pop("WaitForGeneratorPlacementReadiness", None)
    if storage_type != "EFS":
        states.pop("MeasureDatasetSizeEFS", None)
    if storage_type != "S3":
        states.pop("MeasureDatasetSize", None)

    return {
        "StartAt": "RecordStartTime",
        "States": states,
    }