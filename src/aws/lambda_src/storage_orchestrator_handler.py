import json
import os
import time

import boto3


CATEGORIES = ["airplane", "elephant", "bus"]

ec2 = boto3.client("ec2")
ssm = boto3.client("ssm")
s3 = boto3.client("s3")


def _run_ssm(instance_id: str, commands: list[str], comment: str, timeout_seconds: int = 600) -> str:
    response = ssm.send_command(
        InstanceIds=[instance_id],
        DocumentName="AWS-RunShellScript",
        Comment=comment,
        Parameters={"commands": commands},
        TimeoutSeconds=timeout_seconds,
    )
    command_id = response["Command"]["CommandId"]
    deadline = time.time() + timeout_seconds

    while time.time() < deadline:
        try:
            invocation = ssm.get_command_invocation(CommandId=command_id, InstanceId=instance_id)
        except ssm.exceptions.InvocationDoesNotExist:
            time.sleep(2)
            continue
        status = invocation["Status"]
        if status == "Success":
            return invocation.get("StandardOutputContent", "")
        if status in {"Cancelled", "TimedOut", "Failed", "Cancelling"}:
            stderr = invocation.get("StandardErrorContent", "")
            stdout = invocation.get("StandardOutputContent", "")
            raise RuntimeError(
                f"SSM command failed on {instance_id} with status {status}. "
                f"stdout={stdout} stderr={stderr}"
            )
        time.sleep(5)

    raise TimeoutError(f"Timed out waiting for SSM command {command_id} on {instance_id}")


def _measure_s3_dataset_size_bytes(bucket_name: str, prefix: str = "") -> int:
    total_bytes = 0
    paginator = s3.get_paginator("list_objects_v2")
    paginate_kwargs = {"Bucket": bucket_name}
    if prefix:
        paginate_kwargs["Prefix"] = prefix

    for page in paginator.paginate(**paginate_kwargs):
        for obj in page.get("Contents", []):
            total_bytes += obj.get("Size", 0)

    return total_bytes


def _measure_filesystem_dataset_bytes(instance_id: str, category: str, data_mount_path: str) -> dict[str, int]:
    data_root = f"{data_mount_path.rstrip('/')}/{category}"
    commands = [
        "set -euo pipefail",
        f"DATA_ROOT='{data_root}'",
        "train_images_bytes=$(du -sb \"$DATA_ROOT/train_images\" 2>/dev/null | cut -f1 || echo 0)",
        "train_labels_bytes=$(du -sb \"$DATA_ROOT/labels\" 2>/dev/null | cut -f1 || echo 0)",
        "dataset_size_bytes=$((train_images_bytes + train_labels_bytes))",
        "transfer_bytes=$((train_images_bytes + train_labels_bytes))",
        "printf '{\"dataset_size_bytes\":%s,\"efs_write_bytes\":%s,\"efs_read_bytes\":%s}\n' \"$dataset_size_bytes\" \"$transfer_bytes\" \"$transfer_bytes\"",
    ]
    stdout = _run_ssm(instance_id, commands, "Measure filesystem dataset size", timeout_seconds=600)
    payload_line = stdout.strip().splitlines()[-1] if stdout.strip() else "{}"
    measured = json.loads(payload_line)
    return {
        "dataset_size_bytes": int(measured.get("dataset_size_bytes", 0)),
        "efs_write_bytes": int(measured.get("efs_write_bytes", 0)),
        "efs_read_bytes": int(measured.get("efs_read_bytes", 0)),
    }


def _describe_running_instances(tag_key: str, tag_value: str, node_role: str) -> list[dict]:
    paginator = ec2.get_paginator("describe_instances")
    instances: list[dict] = []
    for page in paginator.paginate(
        Filters=[
            {"Name": f"tag:{tag_key}", "Values": [tag_value]},
            {"Name": "tag:NodeRole", "Values": [node_role]},
            {"Name": "instance-state-name", "Values": ["running"]},
        ]
    ):
        for reservation in page.get("Reservations", []):
            instances.extend(reservation.get("Instances", []))
    return sorted(instances, key=lambda item: item["InstanceId"])


def _get_data_volume_id(instance: dict, data_device_name: str) -> str:
    for mapping in instance.get("BlockDeviceMappings", []):
        if mapping.get("DeviceName") == data_device_name and "Ebs" in mapping:
            return mapping["Ebs"]["VolumeId"]

    root_device_name = instance.get("RootDeviceName")
    for mapping in instance.get("BlockDeviceMappings", []):
        if mapping.get("DeviceName") != root_device_name and "Ebs" in mapping:
            return mapping["Ebs"]["VolumeId"]

    raise RuntimeError(f"No data EBS volume found for instance {instance['InstanceId']}")


def _unmount_generator_volume(instance_id: str, data_mount_path: str) -> None:
    commands = [
        "set -euxo pipefail",
        f"if mountpoint -q {data_mount_path}; then",
        f"  umount -l {data_mount_path}",
        "fi",
    ]
    _run_ssm(instance_id, commands, "Unmount generator data volume")


def _mount_attached_volume_on_path(
    evaluator_instance_id: str,
    source_volume_id: str,
    mount_path: str,
) -> None:
    safe_mount_path = mount_path.rstrip("/") or "/"
    volume_id_no_dash = source_volume_id.replace("-", "")
    commands = [
        "set -euxo pipefail",
        f"MOUNT_PATH='{safe_mount_path}'",
        f"VOLUME_ID='{source_volume_id}'",
        f"VOLUME_ID_NODASH='{volume_id_no_dash}'",
        "mkdir -p \"$MOUNT_PATH\"",
        # Wait for device enumeration to complete
        "udevadm settle --timeout=30 || true",
        "sleep 2",
        "DEVICE=''",
        "if [ -b /dev/xvdf ]; then DEVICE='/dev/xvdf'; fi",
        "if [ -z \"$DEVICE\" ] && [ -e \"/dev/disk/by-id/nvme-Amazon_Elastic_Block_Store_${VOLUME_ID_NODASH}\" ]; then",
        "  DEVICE=$(readlink -f \"/dev/disk/by-id/nvme-Amazon_Elastic_Block_Store_${VOLUME_ID_NODASH}\")",
        "fi",
        "if [ -z \"$DEVICE\" ]; then",
        "  for _ in $(seq 1 30); do",
        "    CANDIDATE=$(ls /dev/disk/by-id/nvme-Amazon_Elastic_Block_Store_${VOLUME_ID_NODASH} 2>/dev/null | head -n1 || true)",
        "    if [ -n \"$CANDIDATE\" ]; then",
        "      DEVICE=$(readlink -f \"$CANDIDATE\")",
        "      break",
        "    fi",
        "    sleep 2",
        "  done",
        "fi",
        "if [ -z \"$DEVICE\" ]; then",
        "  echo \"Could not resolve Linux device for volume $VOLUME_ID\" >&2",
        "  ls -l /dev/disk/by-id/ >&2 || true",
        "  exit 1",
        "fi",
        "FS_TARGET=\"$DEVICE\"",
        "if ! blkid -p -s TYPE -o value \"$DEVICE\" >/dev/null 2>&1; then",
        "  PART_WITH_FS=$(lsblk -lnpo NAME,TYPE,FSTYPE \"$DEVICE\" | awk '$2 == \"part\" && $3 != \"\" {print $1; exit}')",
        "  if [ -n \"$PART_WITH_FS\" ]; then",
        "    FS_TARGET=\"$PART_WITH_FS\"",
        "  fi",
        "fi",
        "if ! blkid -p -s TYPE -o value \"$FS_TARGET\" >/dev/null 2>&1; then",
        "  echo \"No filesystem signature found on $DEVICE; attempting ext4 format...\" >&2",
        "  mkfs.ext4 -F \"$DEVICE\"",
        "  FS_TARGET=\"$DEVICE\"",
        "fi",
        "if mountpoint -q \"$MOUNT_PATH\"; then",
        "  CURRENT_SOURCE=$(findmnt -n -o SOURCE --target \"$MOUNT_PATH\" || true)",
        "  if [ \"$CURRENT_SOURCE\" = \"$FS_TARGET\" ] || [ \"$CURRENT_SOURCE\" = \"$DEVICE\" ]; then",
        "    chmod 777 \"$MOUNT_PATH\"",
        "    exit 0",
        "  fi",
        "  umount -l \"$MOUNT_PATH\"",
        "fi",
        "mount \"$FS_TARGET\" \"$MOUNT_PATH\"",
        "chmod 777 \"$MOUNT_PATH\"",
        "mountpoint -q \"$MOUNT_PATH\"",
    ]
    _run_ssm(
        evaluator_instance_id,
        commands,
        f"Mount handed-off volume {source_volume_id} on {mount_path}",
        timeout_seconds=900,
    )


def _ensure_volume_attached_to_instance(
    volume_id: str,
    instance_id: str,
    timeout_seconds: int = 180,
) -> None:
    deadline = time.time() + timeout_seconds

    while time.time() < deadline:
        response = ec2.describe_volumes(VolumeIds=[volume_id])
        volumes = response.get("Volumes", [])
        if not volumes:
            raise RuntimeError(f"Volume {volume_id} not found")

        attachments = volumes[0].get("Attachments", [])
        for attachment in attachments:
            if attachment.get("InstanceId") == instance_id and attachment.get("State") == "attached":
                return

        time.sleep(3)

    raise RuntimeError(
        "Volume attachment verification failed: "
        f"volume {volume_id} was not attached to instance {instance_id} within {timeout_seconds}s"
    )


def handler(event, context):
    action = event.get("action")
    if action == "measure_s3_dataset":
        bucket_name = event.get("bucket_name") or os.environ.get("DATA_BUCKET_NAME", "")
        if not bucket_name:
            raise RuntimeError("DATA_BUCKET_NAME is required for measure_s3_dataset action")

        per_category: dict[str, int] = {}
        for category in CATEGORIES:
            per_category[category] = _measure_s3_dataset_size_bytes(bucket_name, prefix=f"{category}/")

        result = {
            "status": "measured",
            "storage_type": "S3",
            "bucket": bucket_name,
            "categories": CATEGORIES,
            "dataset_size_bytes_per_category": per_category,
            "dataset_size_bytes": sum(per_category.values()),
        }
        print(json.dumps(result))
        return result

    if action == "measure_filesystem_dataset":
        tag_key = os.environ.get("TAG_KEY", "102307084ConfigEncoded")
        tag_value = os.environ["TAG_VALUE"]
        evaluator_node_role = os.environ.get("EVALUATOR_NODE_ROLE", "evaluator")
        data_mount_path = os.environ.get("DATA_MOUNT_PATH", "/mnt/data")

        evaluator_instances = _describe_running_instances(tag_key, tag_value, evaluator_node_role)
        if not evaluator_instances:
            raise RuntimeError("No running evaluator instance found for filesystem measurement")

        evaluator_instance_id = evaluator_instances[0]["InstanceId"]

        per_category: dict[str, dict] = {}
        totals = {"dataset_size_bytes": 0, "efs_write_bytes": 0, "efs_read_bytes": 0}
        for category in CATEGORIES:
            measured = _measure_filesystem_dataset_bytes(
                instance_id=evaluator_instance_id,
                category=category,
                data_mount_path=data_mount_path,
            )
            per_category[category] = measured
            for key in totals:
                totals[key] += measured.get(key, 0)

        result = {
            "status": "measured",
            "storage_type": "EFS",
            "categories": CATEGORIES,
            "instance_id": evaluator_instance_id,
            "per_category": per_category,
            **totals,
        }
        print(json.dumps(result))
        return result

    if action != "merge_ebs_volumes":
        raise ValueError(f"Unsupported action: {action}")

    tag_key = os.environ.get("TAG_KEY", "102307084sConfigEncoded")
    tag_value = os.environ["TAG_VALUE"]
    generator_node_role = os.environ.get("GENERATOR_NODE_ROLE", "generator")
    evaluator_node_role = os.environ.get("EVALUATOR_NODE_ROLE", "evaluator")
    data_device_name = os.environ.get("DATA_DEVICE_NAME", "/dev/xvdf")
    data_mount_path = os.environ.get("DATA_MOUNT_PATH", "/mnt/data")

    generator_instances = _describe_running_instances(tag_key, tag_value, generator_node_role)
    evaluator_instances = _describe_running_instances(tag_key, tag_value, evaluator_node_role)

    if not evaluator_instances:
        raise RuntimeError("No running trainer/evaluator instance found for EBS merge")

    evaluator_instance = evaluator_instances[0]
    evaluator_instance_id = evaluator_instance["InstanceId"]

    if len(generator_instances) != 1:
        raise RuntimeError(
            "EBS orchestration expects exactly one generator instance; "
            f"found {len(generator_instances)}"
        )

    generator_instance = generator_instances[0]
    generator_instance_id = generator_instance["InstanceId"]
    volume_id = _get_data_volume_id(generator_instance, data_device_name)

    _unmount_generator_volume(generator_instance_id, data_mount_path)
    ec2.detach_volume(VolumeId=volume_id, InstanceId=generator_instance_id, Device=data_device_name)
    ec2.get_waiter("volume_available").wait(VolumeIds=[volume_id])

    ec2.attach_volume(
        VolumeId=volume_id,
        InstanceId=evaluator_instance_id,
        Device=data_device_name,
    )
    ec2.get_waiter("volume_in_use").wait(VolumeIds=[volume_id])
    _ensure_volume_attached_to_instance(volume_id=volume_id, instance_id=evaluator_instance_id)
    ec2.modify_instance_attribute(
        InstanceId=evaluator_instance_id,
        BlockDeviceMappings=[{
            "DeviceName": data_device_name,
            "Ebs": {"VolumeId": volume_id, "DeleteOnTermination": True},
        }],
    )
    _mount_attached_volume_on_path(
        evaluator_instance_id=evaluator_instance_id,
        source_volume_id=volume_id,
        mount_path=data_mount_path,
    )

    result = {
        "status": "handed_off",
        "categories": CATEGORIES,
        "generator_instances": [generator_instance_id],
        "evaluator_instance": evaluator_instance_id,
        "handoff_volume_id": volume_id,
        "merged_volume_ids": [],
        "deleted_volume_ids": [],
    }
    print(json.dumps(result))
    return result