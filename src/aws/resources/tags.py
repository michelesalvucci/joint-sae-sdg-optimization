from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from entity.aws_sdg_configuration_set import AwsSdgConfigurationSet


def get_cost_tags(config: AwsSdgConfigurationSet) -> list[dict[str, str]]:
    cost_tag_key   = "102307084ConfigEncoded"
    cost_tag_value = config.encode()
    return [
        {"Key": cost_tag_key, "Value": cost_tag_value},
    ]


def get_iu_tags() -> list[dict[str, str]]:
    return [
        {"Key": "iu:environment", "Value": "sandbox"},
        {"Key": "iu:application", "Value": "study-research"},
        {"Key": "iu:team", "Value": "study-research"},
        {"Key": "iu:project", "Value": "joint-sae-sdg-optimization"},
        {"Key": "iu:platform", "Value": "aws"},
        {"Key": "iu:region", "Value": "eu-central-1"},
        {"Key": "iu:git-repo", "Value": "https://github.com/michelesalvucci/joint-sae-sdg-optimization"},
        {"Key": "iu:stack", "Value": "python"},
        {"Key": "iu:cost-center", "Value": "CC10640"},
        {"Key": "iu:cost-allocation-type", "Value": "direct"},
        {"Key": "iu:classification", "Value": "internal"},
        {"Key": "iu:managed-by", "Value": "cloudformation"},
        {"Key": "iu:status", "Value": "temporary"},
        {"Key": "iu:owner", "Value": "tianxiang.lu@iu.org"},
        {"Key": "iu:cluster", "Value": "program_management"},
    ]
