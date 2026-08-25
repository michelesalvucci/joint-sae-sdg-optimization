import json
import pandas as pd
import sys
from pathlib import Path
from typing import override

from .cloud_provider import CloudProvider

sys.path.append(str(Path(__file__).resolve().parent.parent))

from entity.configuration_set_azure import ConfigurationSetAzure

class AzureProvider(CloudProvider[ConfigurationSetAzure]):
    pass
