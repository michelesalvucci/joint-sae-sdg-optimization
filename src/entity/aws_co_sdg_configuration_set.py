from typing import override

from .aws_sdg_configuration_set import AwsSdgConfigurationSet


class AwsCoSdgConfigurationSet(AwsSdgConfigurationSet):

    @override
    @staticmethod
    def get_dimensions() -> dict[str, list]:
        return AwsSdgConfigurationSet.aws_cloud_dimensions
