import json
import os
import boto3
from datetime import datetime, timezone

s3 = boto3.client("s3")


def _parse_ts(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def handler(event, context):
    generator_hourly_rate    = float(os.environ["GENERATOR_HOURLY_RATE"])
    evaluator_hourly_rate    = float(os.environ["EVALUATOR_HOURLY_RATE"])
    pricing_mult             = float(os.environ["PRICING_MULT"])
    storage_gb_month         = float(os.environ["STORAGE_GB_MONTH"])
    generator_instance_type  = os.environ["GENERATOR_INSTANCE_TYPE"]
    evaluator_instance_type  = os.environ["EVALUATOR_INSTANCE_TYPE"]
    storage_type             = os.environ["STORAGE_TYPE"]
    storage_perf             = os.environ["STORAGE_PERF"]
    compute_units            = int(os.environ["COMPUTE_UNITS"])
    generator_instance_count = int(os.environ["GENERATOR_INSTANCE_COUNT"])
    trainer_instance_count   = int(os.environ["TRAINER_INSTANCE_COUNT"])
    ebs_provisioned_gb       = float(os.environ.get("EBS_PROVISIONED_GB", "0"))
    ebs_iops_cost_month      = float(os.environ.get("EBS_IOPS_COST_MONTH", "0"))
    root_ebs_gb              = float(os.environ.get("ROOT_EBS_GB", "30"))
    root_ebs_gb_month        = float(os.environ.get("ROOT_EBS_GB_MONTH", "0.08"))
    efs_read_cost_per_gb     = float(os.environ.get("EFS_READ_COST_PER_GB", "0"))
    efs_write_cost_per_gb    = float(os.environ.get("EFS_WRITE_COST_PER_GB", "0"))

    execution_id            = event["execution_id"]
    start_ts                = event["start_ts"]
    config_encoded          = event["config_encoded"]
    spot_retries            = event.get("spot_retries", 0)
    evaluator_spot_retries  = event.get("evaluator_spot_retries", 0)
    interruption_timestamps = event.get("interruption_timestamps", [])
    s3_dataset_size_bytes   = event.get("s3_dataset_size_bytes")
    efs_dataset_size_bytes  = event.get("efs_dataset_size_bytes")
    efs_read_bytes          = event.get("efs_read_bytes")
    efs_write_bytes         = event.get("efs_write_bytes")

    # ── Wall-clock runtime ────────────────────────────────────────
    start_dt        = _parse_ts(start_ts)
    end_dt          = datetime.now(timezone.utc)
    runtime_seconds = (end_dt - start_dt).total_seconds()
    runtime_hours   = runtime_seconds / 3600.0

    # ── Per-phase billing windows ─────────────────────────────────
    generator_start_dt = _parse_ts(event["generator_start_ts"])
    generator_end_dt   = _parse_ts(event["generator_end_ts"])
    evaluator_start_dt = _parse_ts(event["evaluator_start_ts"])
    evaluator_end_dt   = _parse_ts(event["evaluator_end_ts"])

    _SHUTDOWN_SECONDS = 90  # 90-second instance shutdown grace period added to every run
    generator_hours = ((generator_end_dt - generator_start_dt).total_seconds() + _SHUTDOWN_SECONDS) / 3600.0
    evaluator_hours = ((evaluator_end_dt - evaluator_start_dt).total_seconds() + _SHUTDOWN_SECONDS) / 3600.0

    # ── Compute costs ─────────────────────────────────────────────
    generator_compute_cost    = generator_hourly_rate * pricing_mult * generator_hours * generator_instance_count
    evaluator_compute_cost    = evaluator_hourly_rate * pricing_mult * evaluator_hours * trainer_instance_count
    total_compute_cost        = generator_compute_cost + evaluator_compute_cost

    generator_compute_cost_od = generator_hourly_rate * generator_hours * generator_instance_count
    evaluator_compute_cost_od = evaluator_hourly_rate * evaluator_hours * trainer_instance_count
    total_compute_cost_od     = generator_compute_cost_od + evaluator_compute_cost_od

    # ── Storage cost (ignoring free tier) ────────────────────────
    dataset_size_gb = 0.0
    dataset_size_source = "provisioned"
    if storage_type == "S3" and s3_dataset_size_bytes is not None:
        dataset_size_gb = float(s3_dataset_size_bytes) / (1024 ** 3)
        dataset_size_source = "s3_measured"
    elif storage_type == "EFS" and efs_dataset_size_bytes is not None:
        dataset_size_gb = float(efs_dataset_size_bytes) / (1024 ** 3)
        dataset_size_source = "efs_measured"
    elif storage_type == "EBS":
        dataset_size_gb = ebs_provisioned_gb
        dataset_size_source = "ebs_provisioned"

    storage_active_hours = generator_hours + evaluator_hours
    run_fraction_of_month = storage_active_hours / 730.0
    storage_cost = 0.0
    efs_transfer_read_cost = 0.0
    efs_transfer_write_cost = 0.0
    efs_read_gb = 0.0
    efs_write_gb = 0.0
    s3_get_count = 0
    s3_put_count = 0
    s3_list_count = 0
    if storage_type == "S3":
        # Approximate storage billing window with active pipeline phases.
        storage_cost = storage_gb_month * dataset_size_gb * run_fraction_of_month

        # PUT requests: generator uploads exactly 2 objects per image (synthetic PNG + label TXT).
        _task_assignments = event.get("task_assignments", [])
        s3_get_count, s3_put_count, s3_list_count = _estimate_s3_counts(_task_assignments)

        storage_cost += s3_get_count  * 0.0000004   # $0.0004 per 1000 GET/HEAD (Tier 2)
        storage_cost += s3_put_count  * 0.000005     # $0.005  per 1000 PUT  (Tier 1)
        storage_cost += s3_list_count * 0.000005     # $0.005  per 1000 LIST (Tier 1)
    elif storage_type == "EBS":
        ebs_volume_hours = storage_active_hours
        storage_cost = storage_gb_month * ebs_provisioned_gb * (ebs_volume_hours / 730.0)
        # io2: provisioned IOPS billed per volume-month over active volume-hours.
        storage_cost += ebs_iops_cost_month * (ebs_volume_hours / 730.0)
    elif storage_type == "EFS":
        storage_cost = storage_gb_month * dataset_size_gb * run_fraction_of_month
        efs_read_gb = float(efs_read_bytes or 0) / (1024 ** 3)
        efs_write_gb = float(efs_write_bytes or 0) / (1024 ** 3)
        efs_transfer_read_cost = efs_read_gb * efs_read_cost_per_gb
        efs_transfer_write_cost = efs_write_gb * efs_write_cost_per_gb
        storage_cost += efs_transfer_read_cost + efs_transfer_write_cost

    # Root EBS (gp3) is attached to every ECS node regardless of storage tier.
    root_ebs_cost = (
        root_ebs_gb_month
        * root_ebs_gb
        * ((generator_hours * generator_instance_count) + (evaluator_hours * trainer_instance_count))
        / 730.0
    )

    # ── Step Functions cost ───────────────────────────────────────
    generator_task_count = max(1, len(event.get("task_assignments", [])))
    storage_state_transitions = 1 if storage_type in {"S3", "EFS"} else (1 if storage_type == "EBS" else 0)
    state_transitions    = 5 + generator_task_count + storage_state_transitions + (spot_retries * 3)
    step_functions_cost  = state_transitions * 0.000025

    # ── Totals ────────────────────────────────────────────────────
    total_actual         = total_compute_cost    + storage_cost + root_ebs_cost
    total_ondemand_equiv = total_compute_cost_od + storage_cost + root_ebs_cost

    result = {
        "execution_id":   execution_id,
        "config_encoded": config_encoded,
        "generator_instance_type": generator_instance_type,
        "evaluator_instance_type": evaluator_instance_type,
        "pricing_strategy": "Spot" if pricing_mult < 1.0 else "On-Demand",
        "storage":        f"{storage_type}/{storage_perf}",
        "compute_units":  compute_units,
        "generator_instance_count": generator_instance_count,
        "trainer_instance_count":   trainer_instance_count,
        "dataset_size_gb": round(dataset_size_gb, 6),
        "dataset_size_source": dataset_size_source,
        "efs_transfer": {
            "read_gb": round(efs_read_gb, 6),
            "write_gb": round(efs_write_gb, 6),
        },
        "runtime": {
            "wall_clock_seconds": round(runtime_seconds, 2),
            "generator_seconds":  round(generator_hours * 3600, 2),
            "evaluator_seconds":  round(evaluator_hours * 3600, 2),
        },
        "spot_retries":            spot_retries,
        "evaluator_spot_retries":  evaluator_spot_retries,
        "interruption_timestamps": interruption_timestamps,
        "s3_requests": {
            "__get_head_count": s3_get_count,
            "__put_count":      s3_put_count,
            "__list_count":     s3_list_count,
        },
        "costs": {
            "__generator_compute_usd":           round(generator_compute_cost, 6),
            "__evaluator_compute_usd":           round(evaluator_compute_cost, 6),
            "__compute_actual_usd":              round(total_compute_cost, 6),
            "__efs_transfer_read_usd":           round(efs_transfer_read_cost, 6),
            "__efs_transfer_write_usd":          round(efs_transfer_write_cost, 6),
            "__storage_usd":                     round(storage_cost, 6),
            "__root_ebs_usd":                    round(root_ebs_cost, 6),
            "total_actual_usd":                  round(total_actual, 6),
            "__total_ondemand_equivalent_usd":   round(total_ondemand_equiv, 6)
        },
        "note": (
            "Storage costs are gross estimates that ignore AWS Free Tier "
            "and Savings Plans. Generator compute is billed for the window "
            "DistributeGenerationTasks → ScaleDownGeneratorASG × generator_instance_count. "
            "Evaluator compute is billed for the window "
            "RunTrainerEvaluator → ScaleDownEvaluatorASG × trainer_instance_count. "
            "A 90-second shutdown grace period is added to both generator and evaluator runtimes. "
            "Storage billing windows are approximated with generator_seconds + evaluator_seconds. "
            "Root EBS (gp3) is billed separately per-node over generator/evaluator active windows. "
            "S3 request costs use amplification factors calibrated from Cost Explorer: "
            "Tier-2 (GET/HEAD) = 2.10x, Tier-1 (LIST) = 1.09x per logical filesystem read; "
            "LIST requests (12.5x more expensive than GET) dominate the S3 request bill. "
            f"Spot rate = On-Demand × 0.72."
        ),
    }

    results_bucket = os.environ.get("RESULTS_BUCKET", "pipeline-results")
    key = f"results/{config_encoded}/runtime-cost-metrics.json"
    s3.put_object(
        Bucket=results_bucket,
        Key=key,
        Body=json.dumps(result, indent=2, default=str),
        ContentType="application/json",
    )

    return result


def _estimate_s3_counts(task_assignments) -> tuple[int, int, int]:
    _total_images = sum(t.get("images_to_generate", 0) for t in task_assignments)
    s3_put_count = _total_images * 2

    # mount-s3 issues a mix of Tier-2 (GET, HEAD) and Tier-1 (LIST / ListObjectsV2)
    # requests per logical filesystem read.  Amplification factors are calibrated from
    # Cost Explorer: 500 images × 100 epochs produced $0.64 in observed S3 request
    # costs (~321k total API calls).  Solving the two-tier cost equation gives:
    #   Tier-2 (GET + HEAD): 2.10 requests per logical read   → $0.0004 / 1 000
    #   Tier-1 (LIST):       1.09 requests per logical read   → $0.005  / 1 000
    # LIST requests are 12.5x more expensive than GET/HEAD and dominate the bill
    # because mount-s3 issues ListObjectsV2 calls for path resolution and directory
    # traversal in addition to the explicit HeadObject / GetObject per file open.
    # Formula covers: train images × epochs × 2 files, val images × (epochs+1) × 2 files,
    # FID reads (capped at _FID_MAX_SAMPLES=1000).
    _S3_TIER2_AMPLIFICATION = 2.10   # GET + HEAD per logical filesystem read
    _S3_TIER1_AMPLIFICATION = 1.09   # LIST (ListObjectsV2) per logical filesystem read
    _VAL_FRACTION = 0.2
    _TRAIN_EPOCHS = 100
    _train_count = int(_total_images * (1 - _VAL_FRACTION))
    _val_count = _total_images - _train_count
    _logical_reads = int(
        _train_count * _TRAIN_EPOCHS * 2
        + _val_count * (_TRAIN_EPOCHS + 1) * 2
        + min(_total_images, 1000)
    )
    s3_get_count  = int(_logical_reads * _S3_TIER2_AMPLIFICATION)
    s3_list_count = int(_logical_reads * _S3_TIER1_AMPLIFICATION)

    return s3_get_count, s3_put_count, s3_list_count
