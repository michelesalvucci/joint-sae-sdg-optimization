import json
import pandas as pd
import sys
from pathlib import Path
from typing import override

from .cloud_provider import CloudProvider

sys.path.append(str(Path(__file__).resolve().parent.parent))

from entity.configuration_set import KEYS, ConfigurationSet
from entity.configuration_set_aws import ConfigurationSetAWS
from sae.parameters import CLOUD_PROVIDER_OUTPUT_ABSOLUTE_DIR
from aws.config_to_iac import config_to_cloudformation
from sae.generation_manager import Individual


class AwsProvider(CloudProvider[ConfigurationSetAWS]):

    @override
    def resume_configuration_set(self, row: pd.Series) -> ConfigurationSet:
        return ConfigurationSetAWS(**{k: v for k, v in row.to_dict().items() if k in KEYS})

    @override
    def generate_templates(self, measurable_candidates: list[Individual]):
        for candidate in measurable_candidates:
            sample = ConfigurationSetAWS(
                num_inference_steps=candidate.config._num_inference_steps,
                resolution=candidate.config._resolution,
                scheduler=candidate.config._scheduler,
                num_generated_images=candidate.config._num_generated_images,
                generator_vcpus=candidate.config._generator_vcpus,
                generator_gpu_type=candidate.config._generator_gpu_type,
                evaluator_vcpus=candidate.config._evaluator_vcpus,
                evaluator_gpu_type=candidate.config._evaluator_gpu_type,
                compute_units=candidate.config._compute_units,
                storage_type=candidate.config._storage_type
            )

            template = config_to_cloudformation(sample, generator_seed=157, evaluator_seed=42)
            config_encoded = sample.encode()
            output_dir = CLOUD_PROVIDER_OUTPUT_ABSOLUTE_DIR / "aws" / f"pipeline_template_{config_encoded}"
            output_dir.mkdir(parents=True, exist_ok=True)
            filename = output_dir / f"pipeline_template_{config_encoded}.json"
            if not filename.exists():
                with filename.open("w") as f:
                    json.dump(template, f, indent=2, default=str)

    @override
    def generate_configuration(self, snapped, row_idx) -> ConfigurationSetAWS:
        return ConfigurationSetAWS(
                num_inference_steps=int(snapped['num_inference_steps'][row_idx]),
                resolution=int(snapped['resolution'][row_idx]),
                scheduler=int(snapped['scheduler'][row_idx]),
                generator_vcpus=int(snapped['generator_vcpus'][row_idx]),
                generator_gpu_type=int(snapped['generator_gpu_type'][row_idx]),
                evaluator_vcpus=int(snapped['evaluator_vcpus'][row_idx]),
                evaluator_gpu_type=int(snapped['evaluator_gpu_type'][row_idx]),
                compute_units=int(snapped['compute_units'][row_idx]),
                num_generated_images=int(snapped['num_generated_images'][row_idx]),
                storage_type=int(snapped['storage_type'][row_idx]),
            )
