"""
Custom Resource Lambda: waits for all ASG instances to be InService and
registered with ECS, then starts the Step Functions state machine execution.

CloudFormation invokes this on stack CREATE (start pipeline) and DELETE/UPDATE
(no-op — teardown is handled by TeardownLambda).

Environment variables:
    WAIT_TIMEOUT_SECONDS  Maximum seconds to poll before failing (default: 480).
"""

import json
import os
import time

import boto3
import cfnresponse

asg_client = boto3.client("autoscaling")
ecs_client = boto3.client("ecs")
sfn_client = boto3.client("stepfunctions")


def _all_instances_in_service(asg_names: list) -> bool:
    resp = asg_client.describe_auto_scaling_groups(AutoScalingGroupNames=asg_names)
    for asg in resp["AutoScalingGroups"]:
        desired = asg["DesiredCapacity"]
        in_service = sum(
            1 for i in asg["Instances"] if i["LifecycleState"] == "InService"
        )
        if in_service < desired:
            return False
    return True


def _registered_container_instances(cluster_name: str) -> int:
    resp = ecs_client.describe_clusters(clusters=[cluster_name])
    clusters = resp.get("clusters", [])
    if not clusters:
        return 0
    return clusters[0].get("registeredContainerInstancesCount", 0)


def handler(event, context):
    try:
        if event["RequestType"] in ("Delete", "Update"):
            cfnresponse.send(event, context, cfnresponse.SUCCESS, {})
            return

        props = event["ResourceProperties"]
        generator_asg = props["GeneratorAsgName"]
        evaluator_asg = props["EvaluatorAsgName"]
        cluster_name = props["EcsClusterName"]
        state_machine_arn = props["StateMachineArn"]
        expected_instances = int(props["ExpectedInstanceCount"])

        timeout = int(os.environ.get("WAIT_TIMEOUT_SECONDS", "480"))
        deadline = time.time() + timeout
        poll_interval = 15

        while time.time() < deadline:
            asgs_ready = _all_instances_in_service([generator_asg, evaluator_asg])
            registered = _registered_container_instances(cluster_name)
            print(
                f"[PipelineStarter] ASGs ready: {asgs_ready}, "
                f"ECS registered: {registered}/{expected_instances}"
            )
            if asgs_ready and registered >= expected_instances:
                break
            time.sleep(poll_interval)
        else:
            cfnresponse.send(
                event,
                context,
                cfnresponse.FAILED,
                {
                    "Error": (
                        f"Timed out after {timeout}s waiting for {expected_instances} "
                        f"instance(s) to register with ECS cluster '{cluster_name}'."
                    )
                },
            )
            return

        sfn_client.start_execution(
            stateMachineArn=state_machine_arn,
            input=json.dumps({}),
        )
        print(f"[PipelineStarter] Started execution of {state_machine_arn}")
        cfnresponse.send(event, context, cfnresponse.SUCCESS, {})

    except Exception as exc:
        print(f"[PipelineStarter] Unexpected error: {exc}")
        cfnresponse.send(event, context, cfnresponse.FAILED, {"Error": str(exc)})
