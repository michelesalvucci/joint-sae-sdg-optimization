import json
import os
import time

import boto3
from botocore.exceptions import ClientError


ecs = boto3.client("ecs")
cfn = boto3.client("cloudformation")
lambda_client = boto3.client("lambda")
s3 = boto3.client("s3")
ec2 = boto3.client("ec2")
efs = boto3.client("efs")


def _chunked(items: list[dict], size: int) -> list[list[dict]]:
    return [items[index:index + size] for index in range(0, len(items), size)]


def _stop_running_tasks(cluster_name: str) -> list[str]:
    stopped_tasks: list[str] = []
    paginator = ecs.get_paginator("list_tasks")
    for page in paginator.paginate(cluster=cluster_name, desiredStatus="RUNNING"):
        for task_arn in page.get("taskArns", []):
            ecs.stop_task(
                cluster=cluster_name,
                task=task_arn,
                reason="Explicit teardown before stack deletion",
            )
            stopped_tasks.append(task_arn)
            print(f"[Teardown] Stopped ECS task {task_arn}")
    return stopped_tasks


def _delete_object_batch(bucket_name: str, objects: list[dict]) -> int:
    if not objects:
        return 0
    deleted = 0
    for batch in _chunked(objects, 1000):
        s3.delete_objects(Bucket=bucket_name, Delete={"Objects": batch, "Quiet": True})
        deleted += len(batch)
    return deleted


def _empty_bucket(bucket_name: str) -> int:
    deleted_objects = 0

    try:
        paginator = s3.get_paginator("list_object_versions")
        for page in paginator.paginate(Bucket=bucket_name):
            versioned_objects = [
                {"Key": item["Key"], "VersionId": item["VersionId"]}
                for item in page.get("Versions", [])
            ]
            delete_markers = [
                {"Key": item["Key"], "VersionId": item["VersionId"]}
                for item in page.get("DeleteMarkers", [])
            ]
            deleted_objects += _delete_object_batch(bucket_name, versioned_objects + delete_markers)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code not in {"NoSuchBucket", "NoSuchKey", "NotImplemented"}:
            raise

    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket_name):
        objects = [{"Key": item["Key"]} for item in page.get("Contents", [])]
        deleted_objects += _delete_object_batch(bucket_name, objects)

    print(f"[Teardown] Deleted {deleted_objects} object entries from s3://{bucket_name}")
    return deleted_objects


def _delete_ebs_volumes(cost_tag_value: str) -> list[str]:
    """Delete all EBS volumes with the config cost tag."""
    deleted_volumes: list[str] = []
    
    try:
        # Find volumes with the cost tag matching this execution
        response = ec2.describe_volumes(
            Filters=[
                {
                    "Name": "tag:102307084ConfigEncoded",
                    "Values": [cost_tag_value]
                }
            ]
        )
        
        for volume in response.get("Volumes", []):
            volume_id = volume["VolumeId"]
            volume_state = volume["State"]
            
            # Only delete volumes that are not in-use or attached
            if volume_state not in {"in-use", "deleting", "deleted"}:
                try:
                    ec2.delete_volume(VolumeId=volume_id)
                    deleted_volumes.append(volume_id)
                    print(f"[Teardown] Deleted EBS volume {volume_id}")
                except ClientError as exc:
                    code = exc.response.get("Error", {}).get("Code", "")
                    if code not in {"InvalidVolume.NotFound", "InvalidVolume.InUse"}:
                        print(f"[Teardown] Warning: Failed to delete EBS volume {volume_id}: {code}")
            else:
                print(f"[Teardown] Skipping EBS volume {volume_id} in state {volume_state}")
    
    except Exception as exc:
        print(f"[Teardown] Error listing/deleting EBS volumes: {exc}")
    
    return deleted_volumes


def _delete_efs_filesystems(cost_tag_value: str) -> list[str]:
    """Delete all EFS filesystems with the config cost tag."""
    deleted_filesystems: list[str] = []
    
    try:
        # List all EFS filesystems
        paginator = efs.get_paginator("describe_file_systems")
        for page in paginator.paginate():
            for filesystem in page.get("FileSystems", []):
                fs_id = filesystem["FileSystemId"]
                
                # Check if filesystem has the cost tag
                try:
                    tags_response = efs.list_tags_for_resource(ResourceId=fs_id)
                    tags = {tag["Key"]: tag["Value"] for tag in tags_response.get("Tags", [])}
                    
                    if tags.get("102307084ConfigEncoded") == cost_tag_value:
                        # Delete mount targets first
                        mount_targets = efs.describe_mount_targets(FileSystemId=fs_id)
                        for mount_target in mount_targets.get("MountTargets", []):
                            mt_id = mount_target["MountTargetId"]
                            try:
                                efs.delete_mount_target(MountTargetId=mt_id)
                                print(f"[Teardown] Deleted EFS mount target {mt_id}")
                            except ClientError as exc:
                                print(f"[Teardown] Warning: Failed to delete mount target {mt_id}: {exc}")
                        
                        # Wait a bit for mount targets to be deleted
                        time.sleep(2)
                        
                        # Delete the filesystem
                        try:
                            efs.delete_file_system(FileSystemId=fs_id)
                            deleted_filesystems.append(fs_id)
                            print(f"[Teardown] Deleted EFS filesystem {fs_id}")
                        except ClientError as exc:
                            print(f"[Teardown] Warning: Failed to delete EFS filesystem {fs_id}: {exc}")
                
                except Exception as exc:
                    print(f"[Teardown] Error processing filesystem {fs_id}: {exc}")
    
    except Exception as exc:
        print(f"[Teardown] Error listing/deleting EFS filesystems: {exc}")
    
    return deleted_filesystems



def _schedule_stack_deletion(stack_name: str, delay_seconds: int, reason: str, context) -> None:
    payload = {
        "action": "delete_stack",
        "stack_name": stack_name,
        "delay_seconds": delay_seconds,
        "reason": reason,
    }
    lambda_client.invoke(
        FunctionName=context.invoked_function_arn,
        InvocationType="Event",
        Payload=json.dumps(payload).encode("utf-8"),
    )
    print(f"[Teardown] Scheduled stack deletion for {stack_name} in {delay_seconds}s")


def handler(event, context):
    action = event.get("action", "prepare_stack_deletion")
    stack_name = event.get("stack_name", os.environ["STACK_NAME"])
    cluster_name = os.environ["ECS_CLUSTER"]
    storage_type = os.environ.get("STORAGE_TYPE", "S3")
    data_bucket_name = os.environ.get("DATA_BUCKET_NAME", "")
    config_encoded = event.get("config_encoded", os.environ.get("CONFIG_ENCODED", ""))

    if action == "prepare_stack_deletion":
        delay_seconds = int(event.get("delay_seconds", os.environ.get("DELETE_DELAY_SECONDS", "20")))
        reason = event.get("reason", "pipeline_completed")
        stopped_tasks = _stop_running_tasks(cluster_name)
        deleted_objects = 0
        deleted_ebs_volumes = []
        deleted_efs_filesystems = []
        
        if storage_type == "S3" and data_bucket_name:
            deleted_objects = _empty_bucket(data_bucket_name)
        
        # Delete EBS volumes and EFS filesystems that were created for this execution
        if config_encoded:
            if storage_type == "EBS":
                deleted_ebs_volumes = _delete_ebs_volumes(config_encoded)
            elif storage_type == "EFS":
                deleted_efs_filesystems = _delete_efs_filesystems(config_encoded)
        
        _schedule_stack_deletion(stack_name, delay_seconds, reason, context)
        return {
            "status": "teardown_prepared",
            "stack_name": stack_name,
            "reason": reason,
            "stopped_tasks": stopped_tasks,
            "deleted_data_bucket_objects": deleted_objects,
            "deleted_ebs_volumes": deleted_ebs_volumes,
            "deleted_efs_filesystems": deleted_efs_filesystems,
            "delete_delay_seconds": delay_seconds,
        }

    if action == "delete_stack":
        delay_seconds = int(event.get("delay_seconds", 0))
        reason = event.get("reason", "pipeline_completed")
        if delay_seconds > 0:
            time.sleep(delay_seconds)
        cfn.delete_stack(StackName=stack_name)
        print(f"[Teardown] Stack deletion initiated for {stack_name}. reason={reason}")
        return {
            "status": "stack_deletion_started",
            "stack_name": stack_name,
            "reason": reason,
        }

    raise ValueError(f"Unsupported action: {action}")