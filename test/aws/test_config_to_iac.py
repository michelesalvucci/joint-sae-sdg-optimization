import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2] / "src"))

from aws.config_to_iac import config_to_cloudformation
from entity.aws_sdg_configuration_set import AwsSdgConfigurationSet


def _read_env(env_list):
    return {item["Name"]: item["Value"] for item in env_list if "Value" in item}


def _read_tags(tags_list):
    return {item["Key"]: item["Value"] for item in tags_list if "Value" in item}


def test_config_to_cloudformation_generates_basic_s3_template():
    config = AwsSdgConfigurationSet(
        num_inference_steps=10,
        resolution=640,
        scheduler=2,
        num_generated_images=75,
        generator_vcpus=4,
        generator_gpu_type=0,
        evaluator_vcpus=4,
        evaluator_gpu_type=0,
        compute_units=1,
        storage_type=0,
    )

    template = config_to_cloudformation(config, generator_seed=157, evaluator_seed=42)

    assert template["AWSTemplateFormatVersion"] == "2010-09-09"
    assert "Description" in template
    assert config.encode() in template["Description"]
    assert "DataBucket" in template["Resources"]
    assert "PipelineStateMachine" in template["Resources"]
    assert "ECSCluster" in template["Resources"]
    assert template["Outputs"]["102307084ConfigEncoded"]["Value"] == config.encode()
    assert template["Outputs"]["StateMachineArn"]["Value"]["Ref"] == "PipelineStateMachine"
    assert template["Outputs"]["ResultsBucketName"]["Value"]["Ref"] == "ResultsBucketName"
    assert template["Outputs"]["DataBucketName"]["Value"]["Ref"] == "DataBucket"

    cluster_tags = _read_tags(template["Resources"]["ECSCluster"]["Properties"]["Tags"])
    assert cluster_tags["102307084ConfigEncoded"] == config.encode()

    generator_tags = _read_tags(template["Resources"]["GeneratorTask"]["Properties"]["Tags"])
    assert generator_tags["102307084ConfigEncoded"] == config.encode()

    pipeline_tags = _read_tags(template["Resources"]["PipelineStateMachine"]["Properties"]["Tags"])
    assert pipeline_tags["102307084ConfigEncoded"] == config.encode()


def test_model_environment_variables_are_forwarded_to_generator_task():
    config = AwsSdgConfigurationSet(
        num_inference_steps=10,
        resolution=640,
        scheduler=2,
        num_generated_images=75,
        generator_vcpus=4,
        generator_gpu_type=0,
        evaluator_vcpus=4,
        evaluator_gpu_type=0,
        compute_units=1,
        storage_type=0,
    )

    template = config_to_cloudformation(config, generator_seed=157, evaluator_seed=42)
    env = _read_env(template["Resources"]["GeneratorTask"]["Properties"]["ContainerDefinitions"][0]["Environment"])

    assert env["NUM_INFERENCE_STEPS"] == "10"
    assert env["RESOLUTION"] == "640"
    assert env["SCHEDULER"] == "DPM"
    assert env["TOTAL_IMAGES"] == "75"
    assert env["TOTAL_TASKS"] == "1"
    assert env["COMPUTE_UNITS"] == "1"
    assert env["STORAGE_TYPE"] == "S3"
    assert env["CONFIG_ENCODED"] == config.encode()
    assert env["BASE_SEED"] == 157
    assert env["CLASSES"] == "airplane,elephant,bus"


def test_multiple_compute_units_enable_sharding_env_vars():
    config = AwsSdgConfigurationSet(
        num_inference_steps=10,
        resolution=640,
        scheduler=2,
        num_generated_images=75,
        generator_vcpus=4,
        generator_gpu_type=0,
        evaluator_vcpus=4,
        evaluator_gpu_type=0,
        compute_units=2,
        storage_type=0,
    )

    template = config_to_cloudformation(config, generator_seed=157, evaluator_seed=42)
    generator_env = _read_env(template["Resources"]["GeneratorTask"]["Properties"]["ContainerDefinitions"][0]["Environment"])

    assert generator_env["TOTAL_TASKS"] == "2"
    assert generator_env["COMPUTE_UNITS"] == "2"

    state_machine_definition = json.loads(
        template["Resources"]["PipelineStateMachine"]["Properties"]["DefinitionString"]["Fn::Sub"]
    )
    step_env = state_machine_definition["States"]["DistributeGenerationTasks"]["Iterator"]["States"]["RunSingleTask"]["Parameters"]["Overrides"]["ContainerOverrides"][0]["Environment"]
    step_env_by_name = {item["Name"]: item for item in step_env}

    assert step_env_by_name["TOTAL_TASKS"]["Value"] == "2"
    assert step_env_by_name["IMAGES_TO_GENERATE"]["Value.$"] == "States.Format('{}', $.images_to_generate)"
    assert step_env_by_name["TASK_INDEX"]["Value.$"] == "States.Format('{}', $.task_index)"
    assert step_env_by_name["CONFIG_ENCODED"]["Value"] == config.encode()


def test_state_machine_distributes_tasks_correctly_when_compute_units_ge_two():
    config = AwsSdgConfigurationSet(
        num_inference_steps=10,
        resolution=640,
        scheduler=2,
        num_generated_images=75,
        generator_vcpus=4,
        generator_gpu_type=0,
        evaluator_vcpus=4,
        evaluator_gpu_type=0,
        compute_units=3,
        storage_type=0,
    )

    template = config_to_cloudformation(config, generator_seed=157, evaluator_seed=42)
    state_machine_definition = json.loads(
        template["Resources"]["PipelineStateMachine"]["Properties"]["DefinitionString"]["Fn::Sub"]
    )
    states = state_machine_definition["States"]

    # Since GPUs-per-instance is always 1, compute_units >= 2 must spin up one
    # generator instance/task per compute unit, spread across distinct instances.
    assert states["ScaleUpGeneratorASG"]["Parameters"]["DesiredCapacity"] == 3
    assert states["AreGeneratorInstancesReady"]["Choices"][0]["Variable"] == "$.generator_cluster_status.ContainerInstanceArns[2]"

    distribute_state = states["DistributeGenerationTasks"]
    assert distribute_state["Type"] == "Map"
    assert distribute_state["ItemsPath"] == "$.task_assignments"
    assert distribute_state["MaxConcurrency"] == 3
    assert distribute_state["Iterator"]["StartAt"] == "InitTaskRetry"

    task_assignments = states["RecordStartTime"]["Parameters"]["task_assignments"]
    assert task_assignments == [
        {"task_index": 0, "images_to_generate": 25},
        {"task_index": 1, "images_to_generate": 25},
        {"task_index": 2, "images_to_generate": 25},
    ]
    assert sum(task["images_to_generate"] for task in task_assignments) == config.get_num_generated_images()

    run_single_task_params = distribute_state["Iterator"]["States"]["RunSingleTask"]["Parameters"]
    assert run_single_task_params["PlacementConstraints"] == [{"Type": "distinctInstance"}]
    step_env_by_name = {
        item["Name"]: item for item in run_single_task_params["Overrides"]["ContainerOverrides"][0]["Environment"]
    }
    assert step_env_by_name["TOTAL_TASKS"]["Value"] == "3"


def test_config_to_cloudformation_uses_efs_resources_when_selected():
    config = AwsSdgConfigurationSet(
        num_inference_steps=10,
        resolution=640,
        scheduler=2,
        num_generated_images=75,
        generator_vcpus=4,
        generator_gpu_type=0,
        evaluator_vcpus=4,
        evaluator_gpu_type=0,
        compute_units=1,
        storage_type=3,
    )

    template = config_to_cloudformation(config)

    resources = template["Resources"]
    assert "EFSFileSystem" in resources
    assert "DataBucket" not in resources
    assert "DataBucketName" not in template["Outputs"]
    assert resources["EFSFileSystem"]["Type"] == "AWS::EFS::FileSystem"


def test_evaluator_instance_properties_are_forwarded_to_evaluator_task():
    config = AwsSdgConfigurationSet(
        num_inference_steps=10,
        resolution=640,
        scheduler=2,
        num_generated_images=75,
        generator_vcpus=4,
        generator_gpu_type=0,
        evaluator_vcpus=8,
        evaluator_gpu_type=0,
        compute_units=1,
        storage_type=0,
    )

    template = config_to_cloudformation(config, generator_seed=157, evaluator_seed=42)
    evaluator_task_properties = template["Resources"]["TrainerEvaluatorTask"]["Properties"]
    evaluator_container = evaluator_task_properties["ContainerDefinitions"][0]
    evaluator_env = _read_env(evaluator_container["Environment"])

    assert evaluator_task_properties["Cpu"] == "8192"
    assert evaluator_container["Name"] == "evaluator"
    assert evaluator_container["Memory"] == 12288
    assert evaluator_env["STORAGE_TYPE"] == "S3"
    assert evaluator_env["CONFIG_ENCODED"] == config.encode()
    assert evaluator_env["SPLIT_SEED"] == 42
    assert evaluator_env["TOTAL_IMAGES"] == "75"
    assert evaluator_env["RESOLUTION"] == "640"
    assert evaluator_env["CLASSES"] == "airplane,elephant,bus"
