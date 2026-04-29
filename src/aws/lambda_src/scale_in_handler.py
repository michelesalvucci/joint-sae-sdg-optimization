import os

import boto3


ecs = boto3.client("ecs")
autoscaling = boto3.client("autoscaling")


def handler(event, context):
    """
    Removes ASG scale-in protection from all container instances registered
    for the given nodeRole.  Must be called before scaling an ASG down to 0,
    otherwise ECS ManagedTerminationProtection keeps the instances stuck.

    Event fields:
        node_role  (str): ECS attribute nodeRole value, e.g. "generator" or "evaluator"
        asg_name   (str): AutoScalingGroup name whose instances to unprotect
    """
    cluster = os.environ["ECS_CLUSTER"]
    node_role = event["node_role"]
    asg_name = event["asg_name"]

    # Collect all container instance ARNs registered with this nodeRole
    container_instance_arns: list[str] = []
    paginator = ecs.get_paginator("list_container_instances")
    for page in paginator.paginate(cluster=cluster, filter=f"attribute:nodeRole == {node_role}"):
        container_instance_arns.extend(page.get("containerInstanceArns", []))

    if not container_instance_arns:
        print(f"[ScaleIn] No container instances found for nodeRole={node_role}")
        return {"node_role": node_role, "unprotected_instance_count": 0}

    # Resolve container instance ARNs → EC2 instance IDs
    response = ecs.describe_container_instances(
        cluster=cluster,
        containerInstances=container_instance_arns,
    )
    ec2_instance_ids = [
        ci["ec2InstanceId"]
        for ci in response.get("containerInstances", [])
        if "ec2InstanceId" in ci
    ]

    if not ec2_instance_ids:
        print(f"[ScaleIn] No EC2 instance IDs resolved for nodeRole={node_role}")
        return {"node_role": node_role, "unprotected_instance_count": 0}

    autoscaling.set_instance_protection(
        InstanceIds=ec2_instance_ids,
        AutoScalingGroupName=asg_name,
        ProtectedFromScaleIn=False,
    )
    print(
        f"[ScaleIn] Removed scale-in protection for {ec2_instance_ids} "
        f"in ASG={asg_name} (nodeRole={node_role})"
    )
    return {"node_role": node_role, "unprotected_instance_count": len(ec2_instance_ids)}
