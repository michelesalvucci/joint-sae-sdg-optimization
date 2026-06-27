"""
Cost tracking utilities for Azure ML pipelines.

Reads ACTUAL job runtimes from Azure ML (including warm-up times) instead of 
relying on script-level timing which misses provisioning/startup overhead.
"""

from datetime import datetime
from typing import Dict, Tuple
from azure.ai.ml import MLClient


def get_actual_job_times(ml_client: MLClient, pipeline_job_name: str) -> Tuple[Dict, Dict]:
    """
    Retrieve ACTUAL billed runtime for pipeline jobs from Azure ML.
    
    Includes:
    - Cluster provisioning time
    - ACR image pull time
    - Container setup time
    - Job execution time
    
    Returns:
        Tuple[Dict, Dict]: (generator_times_dict, evaluator_times_dict)
        
    Each dict contains:
    - start_time: ISO 8601 string
    - end_time: ISO 8601 string
    - duration_seconds: float
    - duration_hours: float
    """
    
    # Get the pipeline job
    pipeline = ml_client.jobs.get(pipeline_job_name)
    
    # Collect generator and evaluator times
    gen_times = {
        "instances": [],
        "total_seconds": 0,
        "total_hours": 0,
    }
    
    eval_times = {
        "start_time": None,
        "end_time": None,
        "total_seconds": 0,
        "total_hours": 0,
    }
    
    # Parse child jobs
    if hasattr(pipeline, 'jobs') and pipeline.jobs:
        for job_name, job_details in pipeline.jobs.items():
            # Retrieve full job details (includes timing)
            job = ml_client.jobs.get(job_name)
            
            start = job.status_start_time
            end = job.status_end_time
            
            if start and end:
                duration_seconds = (end - start).total_seconds()
                duration_hours = duration_seconds / 3600
                
                if "synthetic-data-generation" in job_name or "generator" in job_name:
                    gen_times["instances"].append({
                        "name": job_name,
                        "start_time": start.isoformat(),
                        "end_time": end.isoformat(),
                        "duration_seconds": duration_seconds,
                        "duration_hours": duration_hours,
                    })
                    gen_times["total_seconds"] += duration_seconds
                    gen_times["total_hours"] += duration_hours
                
                elif "model-evaluation" in job_name or "evaluator" in job_name:
                    eval_times["start_time"] = start.isoformat()
                    eval_times["end_time"] = end.isoformat()
                    eval_times["total_seconds"] = duration_seconds
                    eval_times["total_hours"] = duration_hours
    
    return gen_times, eval_times


def print_actual_times(gen_times: Dict, eval_times: Dict):
    """Pretty-print actual job times."""
    print(f"\n{'='*70}")
    print(f"{'ACTUAL JOB RUNTIMES (from Azure ML)':^70}")
    print(f"{'='*70}")
    print(f"\nGenerators ({len(gen_times['instances'])} instances):")
    for instance in gen_times["instances"]:
        print(f"  {instance['name']}")
        print(f"    Start:  {instance['start_time']}")
        print(f"    End:    {instance['end_time']}")
        print(f"    Duration: {instance['duration_hours']:.2f}h ({instance['duration_seconds']:.0f}s)")
    print(f"  TOTAL: {gen_times['total_hours']:.2f}h ({gen_times['total_seconds']:.0f}s)")
    
    print(f"\nEvaluator:")
    print(f"  Start:  {eval_times['start_time']}")
    print(f"  End:    {eval_times['end_time']}")
    print(f"  Duration: {eval_times['total_hours']:.2f}h ({eval_times['total_seconds']:.0f}s)")
    
    print(f"{'='*70}\n")
    print("⚠️  These times include:")
    print("   ✓ Cluster provisioning")
    print("   ✓ ACR image pull")
    print("   ✓ Container setup")
    print("   ✓ Job queuing")
    print("   ✓ Script execution")
    print("   → These are the times you are BILLED for\n")


def compare_timing_methods(script_seconds: float, actual_seconds: float, hourly_rate: float):
    """
    Compare script-level timing vs actual Azure ML timing to show warm-up cost.
    
    Args:
        script_seconds: Time from `time` command output (script only)
        actual_seconds: Time from Azure ML API (includes warm-up)
        hourly_rate: Compute hourly rate in USD
    """
    script_cost = (script_seconds / 3600) * hourly_rate
    actual_cost = (actual_seconds / 3600) * hourly_rate
    warmup_seconds = actual_seconds - script_seconds
    warmup_cost = (warmup_seconds / 3600) * hourly_rate
    
    print(f"\n{'='*70}")
    print(f"{'TIMING METHOD COMPARISON':^70}")
    print(f"{'='*70}")
    print(f"\nScript-level timing (from 'time' command):")
    print(f"  Runtime: {script_seconds:.0f}s ({script_seconds/3600:.2f}h)")
    print(f"  Cost:    ${script_cost:.2f}")
    print(f"\nActual Azure ML timing (includes warm-up):")
    print(f"  Runtime: {actual_seconds:.0f}s ({actual_seconds/3600:.2f}h)")
    print(f"  Cost:    ${actual_cost:.2f}")
    print(f"\nWarm-up overhead:")
    print(f"  Runtime: {warmup_seconds:.0f}s ({warmup_seconds/3600:.2f}h)")
    print(f"  Cost:    ${warmup_cost:.2f} ({100*warmup_cost/actual_cost:.0f}% of total)")
    print(f"{'='*70}\n")
    
    return {
        "script_seconds": script_seconds,
        "actual_seconds": actual_seconds,
        "warmup_seconds": warmup_seconds,
        "script_cost": script_cost,
        "actual_cost": actual_cost,
        "warmup_cost": warmup_cost,
        "warmup_percentage": 100 * warmup_cost / actual_cost,
    }
