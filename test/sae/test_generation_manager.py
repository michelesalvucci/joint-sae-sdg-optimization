import math
import pytest

from generation_manager.generation_manager import GenerationManager, Individual
from generation_manager.aws_joint_sdg_generation_manager import AwsJointSdgGenerationManager
from generation_manager.aws_mo_sdg_generation_manager import AwsMoSdgGenerationManager  
from entity.aws_sdg_configuration_set import AwsSdgConfigurationSet


def _config(
    num_inference_steps=4, resolution=256, scheduler=0, num_generated_images=50,
    generator_vcpus=4, generator_gpu_type=0,
    evaluator_vcpus=4, evaluator_gpu_type=0,
    compute_units=1, storage_type=0,
) -> AwsSdgConfigurationSet:
    """A minimal-resource AWS configuration, feasible by default (0 baseline constraint score)."""
    return AwsSdgConfigurationSet(
        num_inference_steps=num_inference_steps, resolution=resolution, scheduler=scheduler,
        num_generated_images=num_generated_images,
        generator_vcpus=generator_vcpus, generator_gpu_type=generator_gpu_type,
        evaluator_vcpus=evaluator_vcpus, evaluator_gpu_type=evaluator_gpu_type,
        compute_units=compute_units, storage_type=storage_type,
    )


def _gm_joint(seed: int = 1) -> AwsJointSdgGenerationManager:
    return AwsJointSdgGenerationManager(
        crossover_seed=seed, mutation_seed=seed + 1,
        ranking_seed=seed + 2, parent_sampler_seed=seed + 3,
    )

def _gm_mo(seed: int = 1) -> AwsMoSdgGenerationManager:
    return AwsMoSdgGenerationManager(
        crossover_seed=seed, mutation_seed=seed + 1,
        ranking_seed=seed + 2, parent_sampler_seed=seed + 3,
    )

def _population(n: int) -> list[Individual]:
    steps_vals = AwsSdgConfigurationSet.get_dimensions()["num_inference_steps"]
    res_vals = AwsSdgConfigurationSet.get_dimensions()["resolution"]
    return [
        Individual(config=_config(
            num_inference_steps=steps_vals[i % len(steps_vals)],
            resolution=res_vals[i % len(res_vals)],
        ))
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# generate_offspring
# ---------------------------------------------------------------------------

class TestGenerateOffspringDeterminism:

    def test_same_seeds_produce_identical_offspring(self):
        population = _population(6)
        gm1, gm2 = _gm_joint(seed=10), _gm_joint(seed=10)

        offspring1 = gm1.generate_offspring(population)
        offspring2 = gm2.generate_offspring(population)

        genes1 = [gm1._encode_chromosome(ind.config) for ind in offspring1]
        genes2 = [gm2._encode_chromosome(ind.config) for ind in offspring2]
        assert len(offspring1) == len(population)
        assert genes1 == genes2

        # check model-only GM too
        gm1, gm2 = _gm_mo(seed=10), _gm_mo(seed=10)
        offspring1 = gm1.generate_offspring(population)
        offspring2 = gm2.generate_offspring(population)

        genes1 = [gm1._encode_chromosome(ind.config) for ind in offspring1]
        genes2 = [gm2._encode_chromosome(ind.config) for ind in offspring2]
        assert len(offspring1) == len(population)
        assert genes1 == genes2

    def test_different_seeds_produce_different_offspring(self):
        population = _population(6)
        gm1, gm2 = _gm_joint(seed=10), _gm_joint(seed=20)

        offspring1 = gm1.generate_offspring(population)
        offspring2 = gm2.generate_offspring(population)

        genes1 = [gm1._encode_chromosome(ind.config) for ind in offspring1]
        genes2 = [gm2._encode_chromosome(ind.config) for ind in offspring2]
        assert genes1 != genes2

    def test_offspring_size_matches_population_size_for_odd_population(self):
        population = _population(5)
        offspring = _gm_joint(seed=42).generate_offspring(population)
        assert len(offspring) == 5


# ---------------------------------------------------------------------------
# calculate_fitness_objectives
# ---------------------------------------------------------------------------

class TestCalculateFitnessObjectives:

    def test_dominant_individual_gets_strictly_lower_fitness(self):
        # i1 = (0.5, 100, 1.0), i2 = (0.3, 150, 1.5) -> i1 strictly dominates i2.
        i1 = Individual(config=_config(), accuracy=0.37, runtime=1000, cost=1.0)
        i2 = Individual(config=_config(), accuracy=0.27, runtime=1500, cost=1.5)

        gm = _gm_joint()
        gm.calculate_fitness_objectives([i1, i2])

        dist = math.sqrt(3)  # normalized diffs are +-1.0 on each of the 3 axes
        expected_d = 1.0 / (dist + 2)
        assert gm.FO[0] == pytest.approx(expected_d)          # R(i1) = 0
        assert gm.FO[1] == pytest.approx(1.0 + expected_d)     # R(i2) = S(i1) = 1
        assert gm.FO[0] < gm.FO[1]

    def test_dominance_chain_preserves_ranking_order(self):
        i1 = Individual(config=_config(), accuracy=0.36, runtime=1000, cost=1.0)  # dominates i2, i3
        i2 = Individual(config=_config(), accuracy=0.34, runtime=1500, cost=1.2)  # dominates i3
        i3 = Individual(config=_config(), accuracy=0.34, runtime=2000, cost=1.5)

        gm = _gm_joint()
        gm.calculate_fitness_objectives([i1, i2, i3])

        assert gm.FO[0] < gm.FO[1] < gm.FO[2]

    def test_identical_individuals_get_equal_fitness(self):
        population = [Individual(config=_config(), accuracy=0.35, runtime=1000, cost=1.0) for _ in range(3)]

        gm = _gm_joint()
        gm.calculate_fitness_objectives(population)

        assert gm.FO[0] == pytest.approx(gm.FO[1]) == pytest.approx(gm.FO[2])

    def test_non_dominated_set_favors_the_more_isolated_individual(self):
        # Mutually non-dominated trade-offs: none of the three dominates another.
        i1 = Individual(config=_config(), accuracy=0.36, runtime=2000, cost=1.0)
        i2 = Individual(config=_config(), accuracy=0.35, runtime=1000, cost=1.5)
        i3 = Individual(config=_config(), accuracy=0.34, runtime=1500, cost=1.2)

        gm = _gm_joint()
        gm.calculate_fitness_objectives([i1, i2, i3])

        # All raw fitness R(i) == 0 (non-dominated), so FO reduces to the density term d(i).
        expected_d1 = 1.0 / (math.sqrt(1.0**2 + 0.5**2 + 0.4**2) + 2)   # nearest-neighbor dist to i3
        expected_d23 = 1.0 / (math.sqrt(0.5**2 + 0.5**2 + 0.6**2) + 2)  # i2<->i3 mutual nearest distance
        assert gm.FO[0] == pytest.approx(expected_d1)
        assert gm.FO[1] == pytest.approx(expected_d23)
        assert gm.FO[2] == pytest.approx(expected_d23)
        # i1 is farthest from its nearest neighbor -> favored with the lowest (best) fitness.
        assert gm.FO[0] < gm.FO[1]


# ---------------------------------------------------------------------------
# calculate_fitness_constraints
# ---------------------------------------------------------------------------

class TestCalculateFitnessConstraints:

    def test_no_violation_uses_config_baseline_score(self):
        gm = _gm_joint()
        ind = Individual(config=_config(), accuracy=0.35, runtime=1000, cost=1.0)

        gm.calculate_fitness_constraints([ind], bar_A=0.3, bar_C=2.0, bar_T=2000)

        assert gm.FC == [pytest.approx(0.0)]
        assert ind.cost_violation == 0.0
        assert ind.accuracy_violation == 0.0
        assert ind.runtime_violation == 0.0

    def test_cost_violation_is_penalized(self):
        gm = _gm_joint()
        ind1 = Individual(config=_config(), accuracy=0.35, runtime=1000, cost=3.0)
        ind2 = Individual(config=_config(), accuracy=0.35, runtime=1000, cost=1.5)

        gm.calculate_fitness_constraints([ind1, ind2], bar_A=0.3, bar_C=2.0, bar_T=2000)

        assert ind1.cost_violation == pytest.approx(1.0)
        assert gm.FC[0] == pytest.approx(0.5)  # (3.0 - 2.0) / 2.0
        assert ind2.cost_violation == pytest.approx(0.0)
        assert gm.FC[1] == pytest.approx(0.0)

    def test_accuracy_shortfall_is_penalized(self):
        gm = _gm_joint()
        ind = Individual(config=_config(), accuracy=0.27, runtime=1000, cost=1.0)

        gm.calculate_fitness_constraints([ind], bar_A=0.32, bar_C=2.0, bar_T=2000)

        assert ind.accuracy_violation == pytest.approx(0.05)
        assert gm.FC[0] == pytest.approx(0.15625)  # (0.32 - 0.27) / 0.32

    def test_runtime_violation_boundary_is_inclusive(self):
        gm = _gm_joint()
        # Exactly at the threshold already counts as a violation (condition uses >=).
        at_threshold = Individual(config=_config(), accuracy=0.35, runtime=2000, cost=1.0)
        gm.calculate_fitness_constraints([at_threshold], bar_A=0.30, bar_C=2.0, bar_T=2000)
        assert at_threshold.runtime_violation == pytest.approx(0.0)
        assert gm.FC[0] == pytest.approx(0.0)

        over_threshold = Individual(config=_config(), accuracy=0.5, runtime=2500, cost=1.0)
        gm.calculate_fitness_constraints([over_threshold], bar_A=0.3, bar_C=2.0, bar_T=2000)
        assert over_threshold.runtime_violation == pytest.approx(500.0)
        assert gm.FC[0] == pytest.approx(0.25)  # (2500 - 2000) / 2000

    def test_combined_violations_are_additive(self):
        gm = _gm_joint()
        ind = Individual(config=_config(), accuracy=0.27, runtime=2500, cost=3.0)

        gm.calculate_fitness_constraints([ind], bar_A=0.34, bar_C=2.0, bar_T=2000)

        expected = (3.0 - 2.0) / 2.0 + (0.34 - 0.27) / 0.34 + (2500 - 2000) / 2000
        assert gm.FC[0] == pytest.approx(expected)

    def test_config_baseline_violation_is_included(self):
        gm = _gm_joint()
        # compute_units > 1 with an EBS storage type (1/2) trips violate_storage_constraint -> max penalty.
        overprovisioned = _config(compute_units=2, storage_type=1)
        ind = Individual(config=overprovisioned, accuracy=0.35, runtime=1000, cost=1.0)

        gm.calculate_fitness_constraints([ind], bar_A=0.3, bar_C=2.0, bar_T=2000)

        assert gm.FC[0] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# ranking
# ---------------------------------------------------------------------------

class TestRanking:

    def test_ranking_orders_purely_by_objective_when_p_i_is_zero(self):
        gm = _gm_joint()
        population = _population(4)
        gm.FO = [3.0, 1.0, 4.0, 2.0]
        gm.FC = [0.0, 0.0, 0.0, 0.0]

        # fe=0 forces P_i=0 regardless of P_0, so ranking is driven solely by FO.
        ranked = gm.ranking(population, fe=0, FE=100, N_P=4, P_0=0.55)

        assert ranked == [population[1], population[3], population[0], population[2]]

    def test_ranking_orders_purely_by_constraints_when_p_i_is_one(self):
        gm = _gm_joint()
        population = _population(4)
        gm.FO = [0.0, 0.0, 0.0, 0.0]
        gm.FC = [3.0, 1.0, 4.0, 2.0]

        # fe == FE and P_0 = 1.0 force P_i=1, so ranking is driven solely by FC.
        ranked = gm.ranking(population, fe=100, FE=100, N_P=4, P_0=1.0)

        assert ranked == [population[1], population[3], population[0], population[2]]

    def test_ranking_orders_by_weighted_combination(self):
        gm = _gm_joint()
        population = _population(3)
        gm.FO = [1.0, 3.0, 5.0]
        gm.FC = [5.0, 1.0, 2.0]

        # P_0=0.5, fe==FE -> P_i=0.5: combined scores are p0=3.0, p1=2.0, p2=3.5.
        ranked = gm.ranking(population, fe=50, FE=50, N_P=3, P_0=0.5)

        assert ranked == [population[1], population[0], population[2]]


# ---------------------------------------------------------------------------
# assess_pareto_dominance
# ---------------------------------------------------------------------------

class TestAssessParetoDominance:

    def test_strictly_better_in_all_objectives_dominates(self):
        x = Individual(config=_config(), accuracy=0.35, runtime=1000, cost=1.0)
        y = Individual(config=_config(), accuracy=0.34, runtime=1500, cost=1.2)
        assert GenerationManager.assess_pareto_dominance(x, y) is True
        assert GenerationManager.assess_pareto_dominance(y, x) is False

    def test_identical_individuals_do_not_dominate_each_other(self):
        x = Individual(config=_config(), accuracy=0.35, runtime=1000, cost=1.0)
        y = Individual(config=_config(), accuracy=0.35, runtime=1000, cost=1.0)
        assert GenerationManager.assess_pareto_dominance(x, y) is False
        assert GenerationManager.assess_pareto_dominance(y, x) is False

    def test_worse_in_any_dimension_prevents_dominance(self):
        # x has better accuracy but worse cost -> neither dominates the other.
        x = Individual(config=_config(), accuracy=0.36, runtime=1000, cost=2.0)
        y = Individual(config=_config(), accuracy=0.35, runtime=1000, cost=1.0)
        assert GenerationManager.assess_pareto_dominance(x, y) is False
        assert GenerationManager.assess_pareto_dominance(y, x) is False

    def test_equal_in_two_dims_and_strictly_better_in_one_dominates(self):
        baseline = Individual(config=_config(), accuracy=0.35, runtime=1000, cost=1.0)

        better_accuracy = Individual(config=_config(), accuracy=0.36, runtime=1000, cost=1.0)
        assert GenerationManager.assess_pareto_dominance(better_accuracy, baseline) is True

        better_runtime = Individual(config=_config(), accuracy=0.35, runtime=900, cost=1.0)
        assert GenerationManager.assess_pareto_dominance(better_runtime, baseline) is True

        better_cost = Individual(config=_config(), accuracy=0.35, runtime=1000, cost=0.9)
        assert GenerationManager.assess_pareto_dominance(better_cost, baseline) is True