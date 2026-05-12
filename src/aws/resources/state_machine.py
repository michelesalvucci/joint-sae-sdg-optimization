"""
Step Function State Machine Definition
"""
from typing import Any

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from entity.configuration_set_aws import ConfigurationSetAWS


def build_state_machine_definition(
    config: ConfigurationSetAWS,
    parallelism: dict[str, Any],
    is_spot: bool,
    storage_type: str,
    generator_capacity_provider_name: str,
    evaluator_capacity_provider_name: str,
    generator_instance_count: int,
    trainer_instance_count: int,
) -> dict[str, Any]:
    """
        State machine con:
        - RecordStartTime: cattura timestamp di avvio e prepara task_assignments
        - DistributeGenerationTasks (Map): lancia N generator task in parallelo,
            ciascuno con IMAGES_TO_GENERATE e TASK_INDEX iniettati come env vars
        - MergeGeneratedData: per EBS stacca i volumi dei generator e li merge-a
            sul volume dell'istanza trainer/evaluator
        - RunTrainerEvaluator: lancia un solo task finale di training/evaluation
        - CollectMetrics: invoca Lambda per calcolo runtime e costi
        - TeardownResources: stop esplicito dei task residui, pulizia bucket dati e delete stack

    La distribuzione delle immagini è esplicita: ogni task sa esattamente
    quante immagini generare, indipendentemente dal consumo di risorse.
    """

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

    if is_spot:
        run_single_task["Catch"] = [{
            "ErrorEquals": [
                "ECS.AmazonECSException",
                "ECS.InvalidParameterException",
                "States.TaskFailed",
            ],
            "ResultPath": "$.error_info",
            "Next": "RecordInterruption",
        }]
    # Map iterator definition (stati interni al Map)
    iterator_states: dict[str, Any] = {
        "InitTaskRetry": {
            "Type": "Pass",
            "Parameters": {
                "task_index.$": "$.task_index",
                "images_to_generate.$": "$.images_to_generate",
                "spot_retries": 0,
            },
            "Next": "RunSingleTask",
        },
        "RunSingleTask": run_single_task,
    }

    if is_spot:
        iterator_states["RecordInterruption"] = {
            "Type": "Pass",
            "Parameters": {
                "task_index.$": "$.task_index",
                "images_to_generate.$": "$.images_to_generate",
                "spot_retries.$": "States.MathAdd($.spot_retries, 1)",
                "error_info.$": "$.error_info",
            },
            "Next": "WaitForReProvisioning",
        }
        iterator_states["WaitForReProvisioning"] = {
            "Type": "Wait",
            "Seconds": 90,
            "Next": "CheckMaxRetries",
        }
        iterator_states["CheckMaxRetries"] = {
            "Type": "Choice",
            "Choices": [{
                "Variable": "$.spot_retries",
                "NumericGreaterThanEquals": 5,
                "Next": "SpotRetriesExhausted",
            }],
            "Default": "RunSingleTask",
        }
        iterator_states["SpotRetriesExhausted"] = {
            "Type": "Fail",
            "Error": "SpotRetriesExhausted",
            "Cause": "Exceeded maximum Spot interruption retries (5) for this task.",
        }

    # ─── Top-level states ──────────────────────────────────────────
    task_assignments = parallelism["task_assignments"]

    collect_metrics_parameters: dict[str, Any] = {
        "execution_id.$": "$$.Execution.Id",
        "start_ts.$": "$.start_ts",
        "config_encoded.$": "$.config_encoded",
        "spot_retries.$": "$.spot_retries",
        "interruption_timestamps.$": "$.interruption_timestamps",
        "task_assignments": task_assignments,
        "generator_start_ts.$": "$.generator_start.ts",
        "generator_end_ts.$": "$.generator_end.ts",
        "evaluator_start_ts.$": "$.evaluator_start.ts",
        "evaluator_end_ts.$": "$.evaluator_end.ts",
        "evaluator_spot_retries.$": "$.evaluator_spot_retries",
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
                "spot_retries": 0,
                "evaluator_spot_retries": 0,
                "interruption_timestamps": [],
                "task_assignments": task_assignments,
                **({
                    "generator_wait_retries": {"count": 0},
                    "evaluator_wait_retries": {"count": 0},
                    "evaluator_merge_wait_retries": {"count": 0},
                } if is_spot else {}),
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
            "Default": "IncrementGeneratorWaitRetries" if is_spot else "WaitForGeneratorClusterInstances",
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
            "Default": "IncrementEvaluatorWaitRetries" if is_spot else "WaitForEvaluatorClusterInstances",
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
                "action": "measure_filesystem_dataset",
                "category": "${Category}",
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
                "action": "measure_s3_dataset",
                "prefix": "${Category}/",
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
            "Default": "IncrementEvaluatorMergeWaitRetries" if is_spot else "WaitForEvaluatorClusterInstancesForMerge",
        }

        if is_spot:
            states["IncrementEvaluatorMergeWaitRetries"] = {
                "Type": "Pass",
                "Parameters": {"count.$": "States.MathAdd($.evaluator_merge_wait_retries.count, 1)"},
                "ResultPath": "$.evaluator_merge_wait_retries",
                "Next": "CheckEvaluatorMergeWaitMaxRetries",
            }
            states["CheckEvaluatorMergeWaitMaxRetries"] = {
                "Type": "Choice",
                "Choices": [{
                    "Variable": "$.evaluator_merge_wait_retries.count",
                    "NumericGreaterThanEquals": 10,
                    "Next": "EvaluatorInstancesForMergeExhausted",
                }],
                "Default": "WaitForEvaluatorClusterInstancesForMerge",
            }
            states["EvaluatorInstancesForMergeExhausted"] = {
                "Type": "Fail",
                "Error": "EvaluatorInstancesForMergeExhausted",
                "Cause": "Exceeded maximum wait retries (10) for evaluator instances to become ready for EBS merge.",
            }

        states["MergeGeneratedData"] = {
            "Type": "Task",
            "Resource": "${StorageOrchestratorLambda.Arn}",
            "Parameters": {
                "action": "merge_ebs_volumes",
                "category": "${Category}",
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

    if is_spot:
        states["RunTrainerEvaluator"]["Catch"] = [{
            "ErrorEquals": [
                "ECS.AmazonECSException",
                "ECS.InvalidParameterException",
                "States.TaskFailed",
            ],
            "ResultPath": "$.evaluator_error_info",
            "Next": "RecordEvaluatorInterruption",
        }]
        states["RunTrainerEvaluator"]["Retry"] = [{
            "ErrorEquals": ["ECS.ServiceException"],
            "IntervalSeconds": 30,
            "MaxAttempts": 2,
            "BackoffRate": 2.0,
        }]
        states["RecordEvaluatorInterruption"] = {
            "Type": "Pass",
            "Parameters": {
                "start_ts.$": "$.start_ts",
                "config_encoded.$": "$.config_encoded",
                "spot_retries.$": "$.spot_retries",
                "evaluator_spot_retries.$": "States.MathAdd($.evaluator_spot_retries, 1)",
                "interruption_timestamps.$": "$.interruption_timestamps",
                "task_assignments.$": "$.task_assignments",
                "generator_start.$": "$.generator_start",
                "generator_end.$": "$.generator_end",
                "evaluator_start.$": "$.evaluator_start",
                "evaluator_error_info.$": "$.evaluator_error_info",
            },
            "Next": "WaitForEvaluatorReProvisioning",
        }
        states["WaitForEvaluatorReProvisioning"] = {
            "Type": "Wait",
            "Seconds": 90,
            "Next": "CheckEvaluatorMaxRetries",
        }
        states["CheckEvaluatorMaxRetries"] = {
            "Type": "Choice",
            "Choices": [{
                "Variable": "$.evaluator_spot_retries",
                "NumericGreaterThanEquals": 5,
                "Next": "EvaluatorSpotRetriesExhausted",
            }],
            "Default": "RunTrainerEvaluator",
        }
        states["EvaluatorSpotRetriesExhausted"] = {
            "Type": "Fail",
            "Error": "EvaluatorSpotRetriesExhausted",
            "Cause": "Exceeded maximum Spot interruption retries (5) for the evaluator task.",
        }
        states["IncrementGeneratorWaitRetries"] = {
            "Type": "Pass",
            "Parameters": {"count.$": "States.MathAdd($.generator_wait_retries.count, 1)"},
            "ResultPath": "$.generator_wait_retries",
            "Next": "CheckGeneratorWaitMaxRetries",
        }
        states["CheckGeneratorWaitMaxRetries"] = {
            "Type": "Choice",
            "Choices": [{
                "Variable": "$.generator_wait_retries.count",
                "NumericGreaterThanEquals": 10,
                "Next": "GeneratorInstancesExhausted",
            }],
            "Default": "WaitForGeneratorClusterInstances",
        }
        states["GeneratorInstancesExhausted"] = {
            "Type": "Fail",
            "Error": "GeneratorInstancesExhausted",
            "Cause": "Exceeded maximum wait retries (10) for generator instances to become ready.",
        }
        states["IncrementEvaluatorWaitRetries"] = {
            "Type": "Pass",
            "Parameters": {"count.$": "States.MathAdd($.evaluator_wait_retries.count, 1)"},
            "ResultPath": "$.evaluator_wait_retries",
            "Next": "CheckEvaluatorWaitMaxRetries",
        }
        states["CheckEvaluatorWaitMaxRetries"] = {
            "Type": "Choice",
            "Choices": [{
                "Variable": "$.evaluator_wait_retries.count",
                "NumericGreaterThanEquals": 10,
                "Next": "EvaluatorInstancesExhausted",
            }],
            "Default": "WaitForEvaluatorClusterInstances",
        }
        states["EvaluatorInstancesExhausted"] = {
            "Type": "Fail",
            "Error": "EvaluatorInstancesExhausted",
            "Cause": "Exceeded maximum wait retries (10) for evaluator instances to become ready.",
        }

    # Keep only storage-measurement states that can actually be reached in this definition.
    if storage_type != "EFS":
        states.pop("WaitForGeneratorPlacementReadiness", None)
    if storage_type != "EFS":
        states.pop("MeasureDatasetSizeEFS", None)
    if storage_type != "S3":
        states.pop("MeasureDatasetSize", None)

    return {
        "Comment": (
            "Pipeline execution con generazione parallela e trainer/evaluator seriale. "
            "Ogni generator task riceve IMAGES_TO_GENERATE e TASK_INDEX. "
            "Per EBS i volumi dei generator vengono merge-ati sul volume finale prima del training. "
            "A fine pipeline il teardown esplicito ferma i task residui, pulisce il bucket dati e avvia la delete dello stack. "
            "Spot retry incluso nel runtime totale. "
            f"Config: {config.encode()}"
        ),
        "StartAt": "RecordStartTime",
        "States": states,
    }