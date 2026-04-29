import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from surrogate_models import SurrogateModel


class LinearModelSurrogate(SurrogateModel):
    pass 
    # TODO: everything should be overriden to use a linear regression instead of a random forest regressor, and the features should be the same as the ones used in the linear regression baseline