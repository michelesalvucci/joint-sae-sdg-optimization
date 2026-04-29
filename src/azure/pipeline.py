
"""
Pipeline: synthetic data generation → evaluation on Azure ML.

All generator instances write to the same shared datastore path.
File-name uniqueness is guaranteed by INSTANCE_INDEX inside each container.
The evaluator reads the whole shared folder directly.

Storage kind is configured via STORAGE_KIND. The backing storage resource
(blob container or file share) is created automatically before pipeline
submission when it does not already exist.

TODO: there will be a converter ConfigurationSet -> PipelineConfiguration,
      similarly to what is done in "AWS", which is already working.
"""

from enum import Enum

from azure.ai.ml import MLClient, Input, Output, command
from azure.ai.ml.dsl import pipeline
from azure.ai.ml.entities import AmlCompute, AzureBlobDatastore, AzureFileDatastore
from azure.ai.ml.entities._datastore.credentials import AccountKeyCredentials  # SDK v2 private but stable
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient
from azure.storage.fileshare import ShareServiceClient
from azure.core.exceptions import ResourceExistsError


# ---------------------------------------------------------------------------
# Storage configuration  ← edit these values
# ---------------------------------------------------------------------------

class StorageKind(Enum):
    BLOB                 = "blob"         # Azure Blob Storage (default)
    AZURE_FILES_STANDARD = "azure_files"  # Azure Files Standard (NFS/SMB mount)
    AZURE_PREMIUM_SSD    = "premium_ssd"  # Premium_LRS-backed Blob (SSD performance)
    AZURE_ULTRA_DISK     = "ultra_disk"   # UltraSSD_LRS-backed Blob (ultra performance)
    #
    # NOTE: Azure Premium SSD and Ultra Disk are compute-local block devices and
    # cannot serve as shared datastores between separate pipeline jobs.
    # For those kinds, a Blob container is used for the inter-job data path, and
    # the storage account must be provisioned with the matching SKU
    # (Premium_LRS / UltraSSD_LRS) outside this script.

STORAGE_KIND: StorageKind = StorageKind.BLOB  # ← choose storage type here

_STORAGE_ACCOUNT = "YOUR_STORAGE_ACCOUNT"
_ACCOUNT_KEY     = "YOUR_STORAGE_ACCOUNT_KEY"
_DATASTORE_NAME  = "gen_eval_datastore"
_CONTAINER_SHARE = "gen-eval-data"  # blob container name or file share name


# TODO: non c'è vera separazione di storage


# ---------------------------------------------------------------------------
# Storage provisioning
# ---------------------------------------------------------------------------

def _provision_datastore(ml_client: MLClient, kind: StorageKind) -> str:
    """
    Creates the Azure storage resource (container or file share) if it does
    not exist and registers an Azure ML datastore pointing to it.
    Returns the datastore name.
    """
    credentials = AccountKeyCredentials(account_key=_ACCOUNT_KEY)

    if kind == StorageKind.AZURE_FILES_STANDARD:
        svc = ShareServiceClient(
            account_url=f"https://{_STORAGE_ACCOUNT}.file.core.windows.net",
            credential=_ACCOUNT_KEY,
        )
        try:
            svc.create_share(_CONTAINER_SHARE)
        except ResourceExistsError:
            pass
        datastore = AzureFileDatastore(
            name=_DATASTORE_NAME,
            account_name=_STORAGE_ACCOUNT,
            file_share_name=_CONTAINER_SHARE,
            credentials=credentials,
        )
    else:  # BLOB, AZURE_PREMIUM_SSD, AZURE_ULTRA_DISK → Blob container
        svc = BlobServiceClient(
            account_url=f"https://{_STORAGE_ACCOUNT}.blob.core.windows.net",
            credential=_ACCOUNT_KEY,
        )
        try:
            svc.create_container(_CONTAINER_SHARE)
        except ResourceExistsError:
            pass
        datastore = AzureBlobDatastore(
            name=_DATASTORE_NAME,
            account_name=_STORAGE_ACCOUNT,
            container_name=_CONTAINER_SHARE,
            credentials=credentials,
        )

    ml_client.datastores.create_or_update(datastore)
    return _DATASTORE_NAME


def _output_mode(kind: StorageKind) -> str:
    """Azure Files supports direct rw_mount; blob-backed kinds require upload."""
    return "rw_mount" if kind == StorageKind.AZURE_FILES_STANDARD else "upload"


# ---------------------------------------------------------------------------
# Compute
# ---------------------------------------------------------------------------

gpu_cluster = AmlCompute(
    name="gpu-cluster",
    size="Standard_NC6s_v3",  # TODO: study respective typologies
    min_instances=0,
    max_instances=4,
    idle_time_before_scale_down=120,
    tier="low_priority",  # spot equivalent
)


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

NUM_GEN_INSTANCES = 4


_SHARED_GEN_PATH = "generated/"  # single folder all generators write into


def make_gen_job(instance_index: int, num_instances: int, datastore_name: str):
    return command(
        name=f"synthetic-data-generation-{instance_index}",
        code="./generator",
        command="python generate.py --output_data ${{outputs.data}}",
        environment="my-docker-env:1",
        compute="gpu-cluster",
        environment_variables={
            "INSTANCE_INDEX": str(instance_index),
            "NUM_INSTANCES": str(num_instances),
        },
        outputs={
            "data": Output(
                type="uri_folder",
                path=f"azureml://datastores/{datastore_name}/paths/{_SHARED_GEN_PATH}",
                mode=_output_mode(STORAGE_KIND),
            )
        },
    )


# ---------------------------------------------------------------------------
# Evaluator
# (mlflow metric logging belongs in the evaluator container script, not here)
# TODO: log runtime?
# TODO: cost tracking via job tags
# ---------------------------------------------------------------------------

def make_eval_job(datastore_name: str):
    return command(
        name="model-evaluation",
        code="./evaluator",
        command="python evaluate.py --input_data ${{inputs.data}} --metrics ${{outputs.metrics}}",
        environment="my-docker-env:1",
        compute="gpu-cluster",  # TODO: different compute type if needed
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

datastore_name = _provision_datastore(ml_client, STORAGE_KIND)


@pipeline(description="synthetic data generation → evaluation benchmark")
def full_pipeline():
    gen_steps = [
        make_gen_job(i, NUM_GEN_INSTANCES, datastore_name)()
        for i in range(NUM_GEN_INSTANCES)
    ]

    evaluate = make_eval_job(datastore_name)()
    # ensure all generators complete before evaluation starts
    for step in gen_steps:
        evaluate.after(step)

    return {"metrics": evaluate.outputs.metrics}


pipeline_job = full_pipeline()
ml_client.jobs.create_or_update(pipeline_job)