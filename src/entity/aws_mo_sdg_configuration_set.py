from typing import override

from .aws_sdg_configuration_set import AwsSdgConfigurationSet
from .sdg_configuration_set import SdgConfigurationSet


class AwsMoSdgConfigurationSet(AwsSdgConfigurationSet):

    @override
    @staticmethod
    def get_dimensions() -> dict[str, list]:
        return SdgConfigurationSet.get_dimensions()
