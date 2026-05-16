

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from entity.configuration_set_aws import ConfigurationSetAWS
from real_run import __real_run


if __name__ == "__main__":
    sample = ConfigurationSetAWS(
        num_inference_steps=10,
        resolution=256,
        scheduler=3,
        num_generated_images=500,
        generator_vcpus=64,
        generator_gpu_type=0,
        evaluator_vcpus=16,
        evaluator_gpu_type=0,
        compute_units=1,
        storage_type=3
    )

    accuracy, runtime, cost = __real_run(sample, seed=54)
    print(f"accuracy: {accuracy:.4f}, runtime: {runtime:.2f}s, cost: ${cost:.4f}")