import math
import sys, os
from pathlib import Path


sys.path.append(str(Path(__file__).parent.parent.parent))
from entity.aws_sdg_configuration_set import AwsSdgConfigurationSet
from aws.utils import EBS_IOPS_COST_PER_IOPS_MONTH
from aws.resources.tags import get_cost_tags, get_iu_tags
from aws.constants import AZ_SUBNETS, STACK_NAME

_BYTES_PER_GIB = 1024 ** 3
_ESTIMATED_PNG_BYTES_PER_PIXEL = 1.5
_ESTIMATED_LABEL_BYTES_PER_IMAGE = 1024
_DATASET_METADATA_BYTES = 4 * 1024


def _estimate_dataset_size_gb(config: AwsSdgConfigurationSet) -> float:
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


def build_user_data(node_role: str, storage_type: str) -> str:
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


def set_ebs_provisioned_storage(config: AwsSdgConfigurationSet, storage_type: str, storage_perf: str) -> tuple[float, str, int | None, float]:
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


def config_to_storage(resources: dict, config: AwsSdgConfigurationSet, storage_type: str, storage_perf: str) -> dict:
    if storage_type == "S3":
        resources["DataBucket"] = {
            "Type": "AWS::S3::Bucket",
            "Properties": {
                "BucketName": {"Fn::Sub": f"{STACK_NAME.lower()}-data-${{AWS::AccountId}}"},
                "PublicAccessBlockConfiguration": {
                    "BlockPublicAcls": True,
                    "BlockPublicPolicy": True,
                    "IgnorePublicAcls": True,
                    "RestrictPublicBuckets": True,
                },
                "Tags": get_cost_tags(config) + get_iu_tags(),
            },
        }
    elif storage_type == "EFS":
        resources["EFSFileSystem"] = {
            "Type": "AWS::EFS::FileSystem",
            "Properties": {
                "Encrypted": True,
                "FileSystemTags": get_cost_tags(config) + get_iu_tags() + [{"Key": "Name", "Value": f"{STACK_NAME}-efs"}],
            },
        }
        for _az_suffix, _az_name, _az_cidr in AZ_SUBNETS:
            resources[f"EFSMountTarget{_az_suffix}"] = {
                "Type": "AWS::EFS::MountTarget",
                "Properties": {
                    "FileSystemId": {"Ref": "EFSFileSystem"},
                    "SubnetId": {"Ref": f"PipelineSubnet{_az_suffix}"},
                    "SecurityGroups": [{"Ref": "SecurityGroup"}],
                },
            }

    return resources
