from pathlib import Path
from unittest.mock import MagicMock
import pytest

from common_fixtures import TestSaeAlgorithm, TestSurrogate, TestModelOnlySaeAlgorithm, TestCloudOnlySaeAlgorithm, default_state

import sae_algorithm as sae_module
from sae_algorithm import SaeAlgorithm
from generation_manager import GenerationManager, Individual
from entity.configuration_set_aws import ConfigurationSetAWS
from baselines.model_only.mo_generation import ModelOnlyGeneration
from baselines.cloud_only.co_generation import CloudOnlyGeneration


def _cheap_config(num_inference_steps: int = 4, storage_type: int = 0, compute_units: int = 1) -> ConfigurationSetAWS:
    """A minimal-resource AWS configuration that is always feasible regardless of the diffusion params."""
    return ConfigurationSetAWS(
        num_inference_steps=num_inference_steps, resolution=256, scheduler=0,
        num_generated_images=50, generator_vcpus=4, generator_gpu_type=0,
        evaluator_vcpus=4, evaluator_gpu_type=0,
        compute_units=compute_units, storage_type=storage_type,
    )


def existing_population() -> list[Individual]:
    """A population of two real-evaluated candidates, one of which dominates the other in all three objectives."""
    return [
        Individual(config=_cheap_config(4), accuracy=0.35, runtime=200, cost=1.0),
        Individual(config=_cheap_config(10), accuracy=0.32, runtime=250, cost=1.1),
    ]


_LHS_CSV_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "lhs_samples_small.csv"
_CANDIDATES_CSV_1 = Path(__file__).resolve().parent / "fixtures" / "candidates_evaluated_1.csv"
_CANDIDATES_CSV_2 = Path(__file__).resolve().parent / "fixtures" / "candidates_evaluated_2.csv"


def test_start_initializes_state_from_lhs_file(monkeypatch):
    monkeypatch.setattr(sae_module, "RunLogger", MagicMock)
    monkeypatch.setattr(sae_module, "ChartTracker", MagicMock)
    mock_iteration = MagicMock()
    monkeypatch.setattr(SaeAlgorithm, "iteration", mock_iteration)

    algo = TestSaeAlgorithm(state={})
    algo.start(
        lhs_sampled_file=_LHS_CSV_FIXTURE, FE=95,
        crossover_seed=1, mutation_seed=2, ranking_seed=3, parent_sampler_seed=4,
        random_forest_state_seed=5, provider="AWS",
        P_0=0.55, bar_A=0.319, bar_C=1.5, bar_T=2276,
    )

    # Only the two "feasible" rows count; the infeasible (over-provisioned) row is dropped.
    assert algo.state["fe"] == 2
    assert len(algo.state["population"]) == 2
    assert algo.state["cumulative_cost"] == pytest.approx(2.1)
    # Row 1 (acc .35/run 200/cost 1.0) dominates row 2 (acc .32/run 250/cost 1.1) in every objective.
    assert len(algo.state["pareto_front"]) == 1
    assert algo.state["pareto_front"][0].accuracy == pytest.approx(0.35)
    mock_iteration.assert_called_once()


def test_start_is_deterministic(monkeypatch):
    monkeypatch.setattr(sae_module, "RunLogger", MagicMock)
    chart_tracker_mock = MagicMock()
    chart_tracker_mock.plot_all = MagicMock()
    chart_tracker_mock.plot_top_distributions = MagicMock()
    monkeypatch.setattr(sae_module, "ChartTracker", MagicMock(return_value=chart_tracker_mock))
    write_candidates_mock = MagicMock(return_value=Path("mock_candidates.csv"))
    monkeypatch.setattr(sae_module, "write_candidates_to_csv", write_candidates_mock)
    monkeypatch.setattr(sae_module, "write_pareto_front_to_csv", MagicMock())
    monkeypatch.setattr(SaeAlgorithm, "_save_checkpoint", lambda self: Path("fake_checkpoint.pkl"))
    monkeypatch.setattr(SaeAlgorithm, "_SaeAlgorithm__generate_aws_templates", lambda self, candidates: None)

    start_args = {
        "lhs_sampled_file": _LHS_CSV_FIXTURE,
        "FE": 95,
        "crossover_seed": 1,
        "mutation_seed": 2,
        "ranking_seed": 3,
        "parent_sampler_seed": 4,
        "random_forest_state_seed": 5,
        "provider": "AWS",
        "P_0": 0.55,
        "bar_A": 0.319,
        "bar_C": 1.5,
        "bar_T": 2276,
    }

    def run_once():
        write_candidates_mock.reset_mock()
        TestSaeAlgorithm(state={}).start(**start_args)
        candidates, generation = write_candidates_mock.call_args.args
        return generation, [
            (
                tuple(candidate.config.__dict__.values()),
                candidate.accuracy,
                candidate.runtime,
                candidate.cost,
            )
            for candidate in candidates
        ]

    first_run = run_once()
    second_run = run_once()

    assert first_run == second_run


def test_resume_and_fe_advances(monkeypatch):
    mock_iteration = MagicMock()
    monkeypatch.setattr(SaeAlgorithm, "iteration", mock_iteration)

    # Fixture holds one real-evaluated candidate, strictly better than `existing` in all three objectives.
    def _load_checkpoint(self, path):
        self.state = {
            **default_state(),
            "fe": 5,
            "FE": 8,
            "population": existing_population(),
            "pareto_front": [existing_population()[0]],
            "cumulative_cost": 1.0,
        }

    monkeypatch.setattr(TestSaeAlgorithm, "_load_checkpoint", _load_checkpoint)

    algo = TestSaeAlgorithm(state={})
    algo.resume(checkpoint_file=Path("mock.pkl"), candidates_evaluation_file=_CANDIDATES_CSV_2, provider="AWS")

    # fe reaches FE (5 + 2 == 7) so resume() recurses into iteration().
    assert algo.state["fe"] == 7
    assert len(algo.state["surrogate"].retrained_with) == 2
    mock_iteration.assert_called_once()


def test_resume_and_terminates(monkeypatch):
    write_pareto_mock = MagicMock()
    monkeypatch.setattr(sae_module, "write_pareto_front_to_csv", write_pareto_mock)

    # Fixture holds one real-evaluated candidate, strictly better than `existing` in all three objectives.
    def _load_checkpoint(self, path):
        self.state = {
            **default_state(),
            "fe": 5,
            "FE": 6,
            "population": existing_population(),
            "pareto_front": [existing_population()[0]],
            "cumulative_cost": 1.0,
        }

    monkeypatch.setattr(TestSaeAlgorithm, "_load_checkpoint", _load_checkpoint)

    algo = TestSaeAlgorithm(state={})
    algo.resume(checkpoint_file=Path("mock.pkl"), candidates_evaluation_file=_CANDIDATES_CSV_1, provider="AWS")

    # fe reaches FE (5 + 1 == 6) so resume() terminates instead of recursing into iteration().
    assert algo.state["fe"] == 6
    assert len(algo.state["archive"]) == 1
    assert len(algo.state["pareto_front"]) == 2
    assert algo.state["pareto_front"][0].accuracy == pytest.approx(0.35)
    assert algo.state["pareto_front"][1].accuracy == pytest.approx(0.36)
    assert len(algo.state["surrogate"].retrained_with) == 1
    write_pareto_mock.assert_called_once()


def test_iteration_writes_candidates_when_offspring_dominate(monkeypatch):
    write_candidates_mock = MagicMock(return_value=Path("fake_candidates.csv"))
    write_pareto_mock = MagicMock()
    monkeypatch.setattr(sae_module, "write_candidates_to_csv", write_candidates_mock)
    monkeypatch.setattr(sae_module, "write_pareto_front_to_csv", write_pareto_mock)
    monkeypatch.setattr(SaeAlgorithm, "_save_checkpoint", lambda self: Path("fake_checkpoint.pkl"))
    monkeypatch.setattr(SaeAlgorithm, "_SaeAlgorithm__generate_aws_templates", lambda self, candidates: None)

    ind1 = Individual(config=_cheap_config(4), accuracy=0.35, runtime=200, cost=1.0)
    ind2 = Individual(config=_cheap_config(10), accuracy=0.32, runtime=250, cost=1.1)

    # Fixture holds one real-evaluated candidate, strictly better than `existing` in all three objectives.
    def generate_offspring(self, population):
        return [Individual(config=_cheap_config(25)), Individual(config=_cheap_config(50))]

    monkeypatch.setattr(GenerationManager, "generate_offspring", generate_offspring)

    algo = TestSaeAlgorithm(state={
        **default_state(),
        "generation_manager": GenerationManager(crossover_seed=1, mutation_seed=2, ranking_seed=3, parent_sampler_seed=4),
        "FE": 6,
        "population":[ind1, ind2],
        "pareto_front": [ind1, ind2],
        "cumulative_cost": 2.1,
        "generation": 0,
    })

    algo.iteration()

    # Both offspring have far better (predicted) metrics than the real population, so both
    # survive model management/dedup and get flagged for real evaluation.
    write_candidates_mock.assert_called_once()
    written_candidates, generation_arg = write_candidates_mock.call_args.args
    assert len(written_candidates) == 2
    assert generation_arg == 0
    write_pareto_mock.assert_called_once()


def test_iteration_with_no_candidates(monkeypatch):
    monkeypatch.setattr(sae_module, "_MAX_CONSECUTIVE_NO_CANDIDATES", 10)

    ind1 = Individual(config=_cheap_config(4), accuracy=0.35, runtime=200, cost=1.0)
    ind2 = Individual(config=_cheap_config(10), accuracy=0.32, runtime=250, cost=1.1)

    terminate_mock = MagicMock()
    monkeypatch.setattr(TestSaeAlgorithm, "_terminate", terminate_mock)

    # Fixture holds one offspring individual, not better than `existing` in all three objectives.
    def generate_offspring(self, population):
        return [Individual(config=_cheap_config(25)), Individual(config=_cheap_config(50))]
    monkeypatch.setattr(GenerationManager, "generate_offspring", generate_offspring)

    def predict_accuracy(self, cfg):
        return 0.31
    monkeypatch.setattr(TestSurrogate, "predict_accuracy", predict_accuracy)

    def predict_runtime(self, cfg):
        return 270.0
    monkeypatch.setattr(TestSurrogate, "predict_runtime", predict_runtime)

    def predict_cost(self, cfg):
        return 1.1
    monkeypatch.setattr(TestSurrogate, "predict_cost", predict_cost)

    algo = TestSaeAlgorithm(state={
        **default_state(),
        "generation_manager": GenerationManager(crossover_seed=1, mutation_seed=2, ranking_seed=3, parent_sampler_seed=4),
        "FE": 6,
        "population":[ind1, ind2],
        "pareto_front": [ind1, ind2],
        "generation": 0,
    })

    algo.iteration()

    # Assertions
    assert algo.state["generation"] == 9
    assert algo.state["consecutive_no_candidates"] == 9
    assert algo.state["fe"] == 0
    # assert terminate() is called once
    terminate_mock.assert_called_once()


@pytest.mark.parametrize(
    "algorithm_cls, generation_cls, expected_gene_count",
    [
        (TestModelOnlySaeAlgorithm, ModelOnlyGeneration, 4),
        (TestCloudOnlySaeAlgorithm, CloudOnlyGeneration, 6),
    ],
)
def test_start_extends_to_baselines_with_different_dimensions(monkeypatch, algorithm_cls, generation_cls, expected_gene_count):
    """The base SAEA pipeline must run unmodified for baselines whose chromosomes are shorter than the joint 10-gene search space."""
    monkeypatch.setattr(sae_module, "RunLogger", MagicMock)
    monkeypatch.setattr(sae_module, "ChartTracker", MagicMock)
    mock_iteration = MagicMock()
    monkeypatch.setattr(SaeAlgorithm, "iteration", mock_iteration)

    algo = algorithm_cls(state={})
    algo.start(
        lhs_sampled_file=_LHS_CSV_FIXTURE, FE=95,
        crossover_seed=1, mutation_seed=2, ranking_seed=3, parent_sampler_seed=4,
        random_forest_state_seed=5, provider="AWS",
        P_0=0.55, bar_A=0.319, bar_C=1.5, bar_T=2276,
    )

    generation_manager = algo.state["generation_manager"]
    assert isinstance(generation_manager, generation_cls)
    assert len(generation_manager.GENE_RANGES) == expected_gene_count

    offspring = generation_manager.generate_offspring(algo.state["population"])
    assert len(offspring) == len(algo.state["population"])
    for ind in offspring:
        assert len(generation_manager._encode_chromosome(ind.config)) == expected_gene_count
    mock_iteration.assert_called_once()


class TestModelManagement:
    """Unit tests for SaeAlgorithm.__model_management (mangled to _SaeAlgorithm__model_management)."""

    def test_applies_rmse_penalty_and_keeps_still_dominating_candidates(self, monkeypatch):
        RMSE_REDUCTION = 1.00
        monkeypatch.setattr(sae_module, "_RMSE_REDUCTION", RMSE_REDUCTION)

        algo = TestSaeAlgorithm(state={})
        surrogate = TestSurrogate()
        def get_rmse(self):
            return (0.01, 1.0, 0.1, 10.0, 0.5)
        monkeypatch.setattr(TestSurrogate, "get_rmse", get_rmse)

        pareto_ind = Individual(config=_cheap_config(10), accuracy=0.30, runtime=2000, cost=1.0)
        candidate = Individual(config=_cheap_config(4), accuracy=0.31, runtime=750, cost=0.6)

        add_to_pareto_set = algo._SaeAlgorithm__model_management(
            run_logger=MagicMock(), population=[candidate], surrogate_model=surrogate, pareto_front=[pareto_ind],
        )

        assert len(add_to_pareto_set) == 1
        assert add_to_pareto_set[0].accuracy == pytest.approx(0.3)
        assert add_to_pareto_set[0].runtime == pytest.approx(760.0)
        assert add_to_pareto_set[0].cost == pytest.approx(1.1)

    def test_rmse_penalty_can_flip_a_borderline_candidate_to_dominated(self, monkeypatch):
        RMSE_REDUCTION = 1.00
        monkeypatch.setattr(sae_module, "_RMSE_REDUCTION", RMSE_REDUCTION)

        algo = TestSaeAlgorithm(state={})
        surrogate = TestSurrogate()
        def get_rmse(self):
            return (0.01, 1.0, 0.1, 10.0, 0.5)
        monkeypatch.setattr(TestSurrogate, "get_rmse", get_rmse)

        pareto_ind = Individual(config=_cheap_config(10), accuracy=0.50, runtime=50.0, cost=0.3)
        candidate = Individual(config=_cheap_config(4), accuracy=0.51, runtime=45.0, cost=0.1)

        add_to_pareto_set = algo._SaeAlgorithm__model_management(
            run_logger=MagicMock(), population=[candidate], surrogate_model=surrogate, pareto_front=[pareto_ind],
        )

        # After the RMSE penalty the candidate becomes dominated by the pareto individual and is dropped.
        assert add_to_pareto_set == []

    def test_empty_pareto_front_admits_all_valid_candidates(self):
        algo = TestSaeAlgorithm(state={})
        candidates = [
            Individual(config=_cheap_config(4), accuracy=0.40, runtime=1000, cost=0.5),
            Individual(config=_cheap_config(10), accuracy=0.30, runtime=2000, cost=1.0),
        ]

        result = algo._SaeAlgorithm__model_management(
            run_logger=MagicMock(), population=candidates, surrogate_model=TestSurrogate(), pareto_front=[],
        )

        assert len(result) == 2