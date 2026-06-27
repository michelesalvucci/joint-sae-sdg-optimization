
"""
Pipeline: synthetic data generation → evaluation on Azure ML.

All generator instances write to the same shared datastore path.
File-name uniqueness is guaranteed by INSTANCE_INDEX inside each container.
The evaluator reads the whole shared folder directly.

Storage kind and all pipeline parameters are configured via PIPELINE_CONFIG.
The backing storage resource (blob container or file share) is created 
automatically before pipeline submission when it does not already exist.

TODO: there will be a converter ConfigurationSet -> PipelineConfiguration,
      similarly to what is done in "AWS", which is already working.
"""

import time
from datetime import datetime
from enum import Enum

from azure.ai.ml import MLClient, Input, Output, command
from azure.ai.ml.dsl import pipeline
from azure.ai.ml.entities import (
    AmlCompute, AzureBlobDatastore, AzureFileDatastore, Environment
)
from azure.ai.ml.entities._datastore.credentials import AccountKeyCredentials  # SDK v2 private but stable
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient
from azure.storage.fileshare import ShareServiceClient
from azure.core.exceptions import ResourceExistsError


# ---------------------------------------------------------------------------
# Storage and compute configuration
# ---------------------------------------------------------------------------

class StorageKind(Enum):
    BLOB                 = "blob"         # Azure Blob Storage (default)
    AZURE_FILES_STANDARD = "azure_files"  # Azure Files Standard (NFS/SMB mount)
    AZURE_PREMIUM_SSD    = "premium_ssd"  # Premium_LRS-backed Blob (SSD performance)
    AZURE_ULTRA_DISK     = "ultra_disk"   # UltraSSD_LRS-backed Blob (ultra performance)
    #
    # NOTE: Azure Premium SSD and Ultra Disk are compute-local block devices.
    # When num_gen_instances <= 1, they can be used with rw_mount:
    # - Generator job writes to local compute storage (rw_mount)
    # - Generator job terminates → automatic detach
    # - Evaluator job attaches to same mount for reading
    # For num_gen_instances > 1, a Blob container backs the data path.
    # The storage account must be provisioned with matching SKU
    # (Premium_LRS / UltraSSD_LRS) when using Premium SSD/Ultra Disk kinds.


class PipelineConfig:
    """Configuration for synthetic data generation → evaluation pipeline."""
    
    def __init__(
        self,
        # Compute configuration
        generator_compute_size: str,
        evaluator_compute_size: str,
        num_gen_instances: int,
        # Storage configuration
        storage_kind: StorageKind,
        storage_account: str,
        storage_account_key: str,
        # Generator model hyperparameters
        num_inference_steps: int,
        resolution: int,
        scheduler: str,
        total_images: int,
        base_seed: int,
    ):
        # Compute
        self.generator_compute_size = generator_compute_size
        self.evaluator_compute_size = evaluator_compute_size
        self.num_gen_instances = num_gen_instances
        
        # Storage
        self.storage_kind = storage_kind
        self.storage_account = storage_account
        self.storage_account_key = storage_account_key
        self.datastore_name = "gen_eval_datastore"
        self.container_share = "gen-eval-data"
        
        # Generator model hyperparameters
        self.num_inference_steps = num_inference_steps
        self.resolution = resolution
        self.scheduler = scheduler
        self.total_images = total_images
        self.base_seed = base_seed
    
    def get_generator_env_vars(self, instance_index: int) -> dict:
        """Generate environment variables for a generator instance."""
        return {
            "INSTANCE_INDEX": str(instance_index),
            "NUM_INSTANCES": str(self.num_gen_instances),
            "TASK_INDEX": str(instance_index),
            "TOTAL_TASKS": str(self.num_gen_instances),
            "NUM_INFERENCE_STEPS": str(self.num_inference_steps),
            "RESOLUTION": str(self.resolution),
            "SCHEDULER": self.scheduler,
            "TOTAL_IMAGES": str(self.total_images),
            "BASE_SEED": str(self.base_seed),
            "COMPUTE_UNITS": str(self.num_gen_instances),
            "STORAGE_TYPE": self.storage_kind.value,
        }


# ---------------------------------------------------------------------------
# EDIT THESE VALUES TO CONFIGURE THE PIPELINE
# ---------------------------------------------------------------------------

PIPELINE_CONFIG = PipelineConfig(
    # Compute configuration
    generator_compute_size="Standard_NC6s_v3",
    evaluator_compute_size="Standard_NC6s_v3",
    num_gen_instances=4,
    # Storage configuration
    storage_kind=StorageKind.BLOB,
    storage_account="YOUR_STORAGE_ACCOUNT",
    storage_account_key="YOUR_STORAGE_ACCOUNT_KEY",
    # Generator model hyperparameters
    num_inference_steps=50,
    resolution=512,
    scheduler="dpm_solver++",
    total_images=100,
    base_seed=42,
)


# ---------------------------------------------------------------------------
# ACR configuration  ← edit these values
# ---------------------------------------------------------------------------

_ACR_NAME = "YOUR_ACR_NAME"  # e.g., "myacr"
_GENERATOR_IMAGE = f"{_ACR_NAME}.azurecr.io/synthetic-dataset-generator:latest"
_EVALUATOR_IMAGE = f"{_ACR_NAME}.azurecr.io/synthetic-dataset-evaluator:latest"
_GEN_ENV_NAME = "sdg-generator-env"
_EVAL_ENV_NAME = "sdg-evaluator-env"


# ---------------------------------------------------------------------------
# Cost tracking configuration
# ---------------------------------------------------------------------------

# Azure ML compute pricing (USD/hour) - Update these based on your region
# Reference: https://azure.microsoft.com/en-us/pricing/details/machine-learning/
COMPUTE_HOURLY_RATE = {
    "Standard_NC6s_v3": 0.90,   # 6 cores, 1x V100 GPU (example rate)
}

# Storage pricing (USD/GB/month or per operation)
STORAGE_HOURLY_RATE = 0.05  # Blob storage rough estimate per hour
STORAGE_GB_MONTH = 0.0208   # Per GB per month

PIPELINE_TAGS = {
    "environment": "ml-pipeline",
    "project": "synthetic-data-generation",
    "cost-tracking": "enabled",
    "cost-allocation": "sdg-pipeline",  # Use this in Cost Management after 24h
}


# ---------------------------------------------------------------------------
# Cost calculator
# ---------------------------------------------------------------------------

class CostCalculator:
    """Simple real-time cost estimator for Azure ML jobs."""
    
    def __init__(self, compute_size: str = "Standard_NC6s_v3"):
        self.compute_size = compute_size
        self.hourly_rate = COMPUTE_HOURLY_RATE.get(compute_size, 0.90)
    
    def hours_to_cost(self, hours: float) -> float:
        """Convert runtime hours to estimated cost (USD)."""
        return hours * self.hourly_rate
    
    def seconds_to_cost(self, seconds: float) -> float:
        """Convert runtime seconds to estimated cost (USD)."""
        return self.hours_to_cost(seconds / 3600)
    
    def estimate_pipeline_cost(self, num_generators: int, gen_seconds: float, eval_seconds: float) -> dict:
        """
        Estimate total pipeline cost.
        
        Args:
            num_generators: Number of parallel generator instances
            gen_seconds: Average runtime per generator in seconds
            eval_seconds: Evaluator runtime in seconds
        
        Returns:
            Dictionary with cost breakdown
        """
        gen_cost = self.seconds_to_cost(gen_seconds) * num_generators
        eval_cost = self.seconds_to_cost(eval_seconds)
        total_cost = gen_cost + eval_cost
        
        return {
            "generators": {
                "count": num_generators,
                "runtime_seconds": gen_seconds,
                "runtime_hours": gen_seconds / 3600,
                "cost_usd": gen_cost,
            },
            "evaluator": {
                "runtime_seconds": eval_seconds,
                "runtime_hours": eval_seconds / 3600,
                "cost_usd": eval_cost,
            },
            "total": {
                "cost_usd": total_cost,
                "compute_type": self.compute_size,
                "hourly_rate_usd": self.hourly_rate,
            }
        }
    
    def print_cost_summary(self, cost_dict: dict):
        """Pretty-print cost summary."""
        print(f"\n{'='*70}")
        print(f"{'COST ANALYSIS (Estimated)':^70}")
        print(f"{'='*70}")
        print(f"Compute Type: {cost_dict['total']['compute_type']} @ ${cost_dict['total']['hourly_rate_usd']}/hour")
        print(f"\nGenerators ({cost_dict['generators']['count']} instances):")
        print(f"  Runtime:  {cost_dict['generators']['runtime_hours']:.2f} hours ({cost_dict['generators']['runtime_seconds']:.0f}s)")
        print(f"  Cost:     ${cost_dict['generators']['cost_usd']:.2f}")
        print(f"\nEvaluator:")
        print(f"  Runtime:  {cost_dict['evaluator']['runtime_hours']:.2f} hours ({cost_dict['evaluator']['runtime_seconds']:.0f}s)")
        print(f"  Cost:     ${cost_dict['evaluator']['cost_usd']:.2f}")
        print(f"\n{'TOTAL ESTIMATED COST: ${:.2f}':^70}".format(cost_dict['total']['cost_usd']))
        print(f"{'='*70}\n")
        print("⚠️  Note: This is an estimate. Actual costs depend on:")
        print("   - Actual runtime (may differ if job queueing/startup delays occur)")
        print("   - Storage operations (data transfer, storage duration)")
        print("   - Any additional services (ACR pulls, monitoring, etc.)")
        print("   - Regional pricing variations")
        print("\nFor exact costs, check Azure Cost Management after 24 hours using tags:")
        print(f"   {PIPELINE_TAGS}\n")


# ---------------------------------------------------------------------------
# Storage provisioning
# ---------------------------------------------------------------------------

def _provision_datastore(ml_client: MLClient, config: PipelineConfig) -> str:
    """
    Creates the Azure storage resource (container or file share) if it does
    not exist and registers an Azure ML datastore pointing to it.
    Returns the datastore name.
    """
    credentials = AccountKeyCredentials(account_key=config.storage_account_key)

    if config.storage_kind == StorageKind.AZURE_FILES_STANDARD:
        svc = ShareServiceClient(
            account_url=f"https://{config.storage_account}.file.core.windows.net",
            credential=config.storage_account_key,
        )
        try:
            svc.create_share(config.container_share)
        except ResourceExistsError:
            pass
        datastore = AzureFileDatastore(
            name=config.datastore_name,
            account_name=config.storage_account,
            file_share_name=config.container_share,
            credentials=credentials,
        )
    else:  # BLOB, AZURE_PREMIUM_SSD, AZURE_ULTRA_DISK → Blob container
        svc = BlobServiceClient(
            account_url=f"https://{config.storage_account}.blob.core.windows.net",
            credential=config.storage_account_key,
        )
        try:
            svc.create_container(config.container_share)
        except ResourceExistsError:
            pass
        datastore = AzureBlobDatastore(
            name=config.datastore_name,
            account_name=config.storage_account,
            container_name=config.container_share,
            credentials=credentials,
        )

    ml_client.datastores.create_or_update(datastore)
    return config.datastore_name


def _output_mode(storage_kind: StorageKind, num_gen_instances: int = 1) -> str:
    """
    Determine output/input mount mode based on storage kind and generator count.
    
    - AZURE_FILES_STANDARD: always rw_mount (shared network storage)
    - AZURE_PREMIUM_SSD / AZURE_ULTRA_DISK: rw_mount only if single generator
      (leverages automatic detach-attach between jobs)
    - BLOB: upload/download (default fallback)
    """
    if storage_kind == StorageKind.AZURE_FILES_STANDARD:
        return "rw_mount"
    elif storage_kind in (StorageKind.AZURE_PREMIUM_SSD, StorageKind.AZURE_ULTRA_DISK):
        # Single generator: use local compute mount with auto detach-attach
        # Multiple generators: fall back to blob upload to avoid contention
        return "rw_mount" if num_gen_instances == 1 else "upload"
    return "upload"  # BLOB and others default to upload


# ---------------------------------------------------------------------------
# Environment provisioning (ACR)
# ---------------------------------------------------------------------------

def _provision_environments(ml_client: MLClient) -> tuple[str, str]:
    """
    Registers Azure ML environments pointing to Docker images in ACR.
    Returns (generator_env_name, evaluator_env_name).
    """
    # Generator environment
    gen_env = Environment(
        name=_GEN_ENV_NAME,
        image=_GENERATOR_IMAGE,
        description="Synthetic dataset generator environment from ACR",
    )
    ml_client.environments.create_or_update(gen_env)

    # Evaluator environment
    eval_env = Environment(
        name=_EVAL_ENV_NAME,
        image=_EVALUATOR_IMAGE,
        description="Model evaluator environment from ACR",
    )
    ml_client.environments.create_or_update(eval_env)

    return _GEN_ENV_NAME, _EVAL_ENV_NAME


# ---------------------------------------------------------------------------
# Compute
# ---------------------------------------------------------------------------

def create_gpu_cluster(config: PipelineConfig) -> AmlCompute:
    """Create GPU cluster from configuration."""
    return AmlCompute(
        name="gpu-cluster",
        size=config.generator_compute_size,  # Use generator compute type
        min_instances=0,
        max_instances=max(config.num_gen_instances + 1, 4),  # Space for generator + evaluator
        idle_time_before_scale_down=60  # Aggressively scale down after 60s of idle
    )


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

_SHARED_GEN_PATH = "generated/"  # single folder all generators write into


def make_gen_job(
    instance_index: int,
    config: PipelineConfig,
    datastore_name: str,
    env_name: str,
):
    """Create a generator job with configuration."""
    return command(
        name=f"synthetic-data-generation-{instance_index}",
        code="./generator",
        command="python generate.py --output_data ${{outputs.data}}",
        environment=env_name,
        compute="gpu-cluster",
        tags={**PIPELINE_TAGS, "job_type": "generator", "instance": str(instance_index)},
        environment_variables=config.get_generator_env_vars(instance_index),
        outputs={
            "data": Output(
                type="uri_folder",
                path=f"azureml://datastores/{datastore_name}/paths/{_SHARED_GEN_PATH}",
                mode=_output_mode(config.storage_kind, config.num_gen_instances),
            )
        },
    )


# ---------------------------------------------------------------------------
# Evaluator
# (mlflow metric logging belongs in the evaluator container script, not here)
# TODO: log runtime?
# TODO: cost tracking via job tags
# ---------------------------------------------------------------------------

def make_eval_job(config: PipelineConfig, datastore_name: str, env_name: str):
    """
    Create evaluator job.
    
    When config.num_gen_instances <= 1 and using Premium SSD/Ultra Disk:
    - Reads from rw_mount (generator has detached after completion)
    - Evaluator attaches to same mount for reading (automatic)
    """
    return command(
        name="model-evaluation",
        code="./evaluator",
        command="python evaluate.py --input_data ${{inputs.data}} --metrics ${{outputs.metrics}}",
        environment=env_name,
        compute="gpu-cluster",
        tags={**PIPELINE_TAGS, "job_type": "evaluator"},
        inputs={
            "data": Input(
                type="uri_folder",
                path=f"azureml://datastores/{datastore_name}/paths/{_SHARED_GEN_PATH}",
            )
        },
        outputs={
            "metrics": Output(type="uri_folder")
        },
    )


# ---------------------------------------------------------------------------
# Entry point: provision storage, then build and submit the pipeline
# ---------------------------------------------------------------------------

ml_client = MLClient(
    DefaultAzureCredential(),
    subscription_id="YOUR_SUB",
    resource_group_name="YOUR_RG",
    workspace_name="YOUR_WS",
)

# Provision infrastructure using configuration
datastore_name = _provision_datastore(ml_client, PIPELINE_CONFIG)
gen_env_name, eval_env_name = _provision_environments(ml_client)
gpu_cluster = create_gpu_cluster(PIPELINE_CONFIG)
ml_client.compute.create_or_update(gpu_cluster)


@pipeline(description="synthetic data generation → evaluation benchmark")
def full_pipeline():
    """
    Pipeline lifecycle:
    1. Generator job(s) start and write to storage (rw_mount with auto detach on completion)
    2. Generator job(s) complete → compute instances deallocated immediately
    3. Storage automatically detaches from generator instances
    4. Evaluator job starts → reads from storage (auto attach)
    5. Evaluator job completes → all compute deallocated
    """
    gen_steps = [
        make_gen_job(i, PIPELINE_CONFIG, datastore_name, gen_env_name)()
        for i in range(PIPELINE_CONFIG.num_gen_instances)
    ]

    evaluate = make_eval_job(PIPELINE_CONFIG, datastore_name, eval_env_name)()
    # Ensure all generators complete before evaluation starts
    # Generator jobs detach from storage on completion; evaluator then attaches automatically
    for step in gen_steps:
        evaluate.after(step)

    return {"metrics": evaluate.outputs.metrics}


pipeline_job = full_pipeline()
pipeline_job.tags = PIPELINE_TAGS

print(f"\n{'='*70}")
print(f"[PIPELINE] Submitting at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"{'='*70}\n")

ml_client.jobs.create_or_update(pipeline_job)

print(f"\n{'='*70}")
print(f"[PIPELINE] Submitted with job ID: {pipeline_job.name}")
print(f"Monitor the pipeline in Azure ML Studio for detailed runtime metrics")
print(f"{'='*70}\n")

# Print cost tracking info
print("\n" + "!"*70)
print("COST TRACKING INFO:")
print("!"*70)
print(f"Pipeline Tags for Cost Allocation (use in Cost Management after 24h):")
for key, value in PIPELINE_TAGS.items():
    print(f"  {key}: {value}")
print("\nTo get ACTUAL billed time (includes warm-up), run this AFTER pipeline completes:")
print("  from src.azure.cost_tracking import get_actual_job_times, print_actual_times")
print("  gen_times, eval_time = get_actual_job_times(ml_client, pipeline_job.name)")
print("  print_actual_times(gen_times, eval_time)")
print("\nThen calculate costs with actual times:")
print("  cost_calc = CostCalculator('Standard_NC6s_v3')")
print("  costs = cost_calc.estimate_pipeline_cost(")
print(f"      num_generators={PIPELINE_CONFIG.num_gen_instances},")
print("      gen_seconds=gen_times['total_seconds'],")
print("      eval_seconds=eval_time['total_seconds']")
print("  )")
print("  cost_calc.print_cost_summary(costs)")
print("!"*70 + "\n")


