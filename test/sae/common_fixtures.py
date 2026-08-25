from unittest.mock import MagicMock

from sae_algorithm import SaeAlgorithm
from generation_manager import Individual
from baselines.model_only.mo_saea import ModelOnlySaeAlgorithm
from baselines.cloud_only.co_saea import CloudOnlySaeAlgorithm
from cloud_provider.aws_provider import AwsProvider


class TestSurrogate:
    """Stand-in for SurrogateModel: fixed predictions, no sklearn training."""

    __test__ = False

    surrogate_eval_count = 0

    def __init__(self, accuracy: float = 0.9, runtime: float = 50.0, cost: float = 0.3):
        self._accuracy = accuracy
        self._runtime = runtime
        self._cost = cost
        self.retrained_with = None

    def initial_design(self, population):
        pass

    def retrain(self, candidates):
        self.retrained_with = candidates

    def get_rmse(self):
        return (0.01, 1.0, 0.1, 1.0, 0.1)

    def predict_accuracy(self, cfg):
        return self._accuracy

    def predict_runtime(self, cfg):
        return self._runtime

    def predict_cost(self, cfg):
        return self._cost


class TestSaeAlgorithm(SaeAlgorithm):
    __test__ = False

    def surrogate_model(self, random_state):
        return TestSurrogate()


class TestModelOnlySaeAlgorithm(ModelOnlySaeAlgorithm):
    __test__ = False

    def surrogate_model(self, random_state):
        return TestSurrogate()


class TestCloudOnlySaeAlgorithm(CloudOnlySaeAlgorithm):
    __test__ = False

    def surrogate_model(self, random_state):
        return TestSurrogate()


class TestAwsProvider(AwsProvider):
    __test__ = False

    def __init__(self):
        super().__init__()
        self.submitted_jobs = []

    def generate_templates(self, measurable_candidates: list[Individual]):
        print(f"Generating templates for {len(measurable_candidates)} candidates...")


def default_state():
    return {
        "fe": 0,
        "FE": 95,
        "population": [],
        "archive": [],
        "cumulative_cost": 0.0,
        "consecutive_no_candidates": 0,
        "surrogate": TestSurrogate(),
        "run_logger": MagicMock(),
        "chart_tracker": MagicMock(),
        "cloud_provider": TestAwsProvider(),
        "generation": 3,
        "pareto_front": [],
        "NP": 100,
        "P_0": 0.55,
        "bar_A": 0.319,
        "bar_C": 1.5,
        "bar_T": 2276,
    }