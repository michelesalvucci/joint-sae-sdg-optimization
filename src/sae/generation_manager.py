import math
from pathlib import Path
import random

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from entity.configuration_set import ConfigurationSet
from entity.configuration_set_aws import ConfigurationSetAWS

# Cross probability
P_C = 1  # Gu et al. 2022, p. 2706 NP
# Mutation probability
P_M = 0.4  # Gu et al. 2022, p. 2706 NP

class Individual:

    config: ConfigurationSet
    accuracy: float = 0.0
    runtime: float = 0.0
    cost: float = 0.0
    cost_violation: float = 0.0
    accuracy_violation: float = 0.0
    runtime_violation: float = 0.0

    def __init__(
        self,
        config: ConfigurationSet,
        accuracy: float = 0.0,
        runtime: float = 0.0,
        cost: float = 0.0,
        accuracy_violation: float = 0.0,
        cost_violation: float = 0.0,
        runtime_violation: float = 0.0
    ):
        self.config = config
        self.accuracy = accuracy
        self.runtime = runtime
        self.cost = cost
        self.accuracy_violation = accuracy_violation
        self.cost_violation = cost_violation
        self.runtime_violation = runtime_violation

    def set_cost_violation(self, violation: float):
        self.cost_violation = violation

    def get_cost_violation(self) -> float:
        return self.cost_violation
    
    def set_accuracy_violation(self, violation: float):
        self.accuracy_violation = violation
    
    def get_accuracy_violation(self) -> float:
        return self.accuracy_violation
    
    def set_runtime_violation(self, violation: float):  
        self.runtime_violation = violation

    def get_runtime_violation(self) -> float:
        return self.runtime_violation


class GenerationManager:

    FO: list[float] = []
    FC: list[float] = []

    def __init__(self, crossover_seed: int, mutation_seed: int, ranking_seed: int, parent_sampler_seed: int) -> None:
        self.crossover_rng = random.Random(crossover_seed)
        self.mutation_rng = random.Random(mutation_seed)
        self.ranking_rng = random.Random(ranking_seed)
        self.parent_sampler_rng = random.Random(parent_sampler_seed)

    def __getstate__(self) -> dict:
        return {
            "crossover_rng": self.crossover_rng.getstate(),
            "mutation_rng": self.mutation_rng.getstate(),
            "ranking_rng": self.ranking_rng.getstate(),
            "parent_sampler_rng": self.parent_sampler_rng.getstate(),
        }

    def __setstate__(self, state: dict) -> None:
        self.crossover_rng = random.Random()
        self.crossover_rng.setstate(state["crossover_rng"])
        self.mutation_rng = random.Random()
        self.mutation_rng.setstate(state["mutation_rng"])
        self.ranking_rng = random.Random()
        self.ranking_rng.setstate(state["ranking_rng"])
        self.parent_sampler_rng = random.Random()
        self.parent_sampler_rng.setstate(state["parent_sampler_rng"])

    def generate_offspring(self, population: list[Individual]) -> list[Individual]:
        if not population:
            return []

        target_size = len(population)
        parent_genes = [self._encode_chromosome(individual.config) for individual in population]
        offspring: list[Individual] = []

        def mutate(genes: list[int]) -> list[int]:
            mutated = genes.copy()
            if self.mutation_rng.random() < P_M:
                gene_index = self.mutation_rng.randrange(len(mutated))
                mutated[gene_index] = self.mutation_rng.randrange(self.GENE_RANGES[gene_index])
            return mutated

        while len(offspring) < target_size:
            first_parent, second_parent = self.parent_sampler_rng.sample(parent_genes, 2) if len(parent_genes) > 1 else (parent_genes[0], parent_genes[0])

            if self.crossover_rng.random() < P_C:
                first_child_genes, second_child_genes = self._two_point_crossover(first_parent, second_parent)
            else:
                first_child_genes, second_child_genes = first_parent.copy(), second_parent.copy()

            for child_genes in (first_child_genes, second_child_genes):
                corrected_genes = self._correct_genes(mutate(child_genes))
                candidate = self._decode_chromosome(corrected_genes)
                offspring.append(Individual(config=candidate))
                if len(offspring) == target_size:
                    break

        return offspring

    def calculate_fitness_objectives(self, tmp_population: list[Individual]):
        """
        SPEA2 system (Gu et al., 2022, p. 2703)
        tmp_population: P + Q
        """

        k: int = int(math.sqrt(len(tmp_population)))  # Gu et al. 2022, p. 2703

        def s(i: Individual) -> float:
            """
            Strength value - Equation 5
            S(i) =|{j|j ∈ P+Q ∧ i ≻ j }|,
            Number of individuals which is dominated by i in the combined population P+Q.
            """
            return len([j for j in tmp_population if GenerationManager.assess_pareto_dominance(i, j)])

        def r(i: Individual) -> float:
            """
            Raw fitness - Equation 4
            R(i) =  Sum j∈P+Q,j≻i  S(j),
            """
            r_sum = 0.0
            for j in tmp_population:
                if GenerationManager.assess_pareto_dominance(j, i):
                    r_sum += s(j)
            return r_sum

        def sigma(k: int, i: Individual) -> float:
            """
            Euclidean distance from i to the k-th nearest neighbor
            """
            accuracies = [ind.accuracy for ind in tmp_population]
            runtimes = [ind.runtime for ind in tmp_population]
            costs = [ind.cost for ind in tmp_population]
        
            max_a, min_a = max(accuracies), min(accuracies)
            max_r, min_r = max(runtimes), min(runtimes)
            max_c, min_c = max(costs), min(costs)
            distances = []

            for j in tmp_population:
                if i is j:
                    continue
                    
                # Normalization
                diff_a = (i.accuracy - j.accuracy) / (max_a - min_a) if max_a != min_a else 0
                diff_r = (i.runtime - j.runtime) / (max_r - min_r) if max_r != min_r else 0
                diff_c = (i.cost - j.cost) / (max_c - min_c) if max_c != min_c else 0
                
                # Distance calculation
                dist = math.sqrt(diff_a**2 + diff_r**2 + diff_c**2)
                distances.append(dist)

            distances.sort()
            return distances[k-1] if k <= len(distances) else distances[-1]
        
        def d(i: Individual) -> float:
            """
            Equaition 6 - Density estimation method to favor individuals in less crowded regions
            """
            return 1.00 / (sigma(k, i) + 2)

        self.FO = []
        for individual in tmp_population:
            # F(i) = R(i) + D(i) Gu et al. 2022 p. 2703
            fitness = r(individual) + d(individual)
            self.FO.append(fitness)

    def calculate_fitness_constraints(self, tmp_population: list[Individual], bar_A: float, bar_C: float, bar_T: float):
        """
            tmp_popultion: list 
            bar_A: accuracy constraint of single run
            bar_C: budget constraint of single run
            bar_T: time constraint of single run
        """
        self.FC: list[float] = []
        
        for individual in tmp_population:
            contraint_violation = individual.config.constraint_violations_score()
            if individual.cost is not None and individual.cost > bar_C:
                # Penalize cost violations by adding the excess amount to the constraint violation score
                individual.cost_violation = max(0, individual.cost - bar_C)  # Absolute excess cost
                contraint_violation += max(0,(individual.cost - bar_C) / bar_C)  # Normalized excess cost

            if individual.accuracy is not None and individual.accuracy < bar_A:
                individual.accuracy_violation = max(0, bar_A - individual.accuracy)  # Absolute shortfall
                contraint_violation += max(0, (bar_A - individual.accuracy) / bar_A)  # Normalized shortfall

            if individual.runtime is not None and individual.runtime >= bar_T:
                individual.runtime_violation = max(0, individual.runtime - bar_T)  # Absolute excess time
                contraint_violation += max(0, (individual.runtime - bar_T) / bar_T)  # Normalized excess time

            self.FC.append(contraint_violation)

    def ranking(self, tmp_population: list[Individual], fe: int, FE: int, N_P: int, P_0: float) -> list[Individual]:
        """
            Inspired on Algorithm 2 from Gu et al. 2022, p. 2705,
            but re-adapted to account for unmeasurable infeasibilities while avoiding death penalties to not distort Random Forest learning

            P_0: 0.45 by default in Runarsson & Yao (2000), p. 292
        """
        T = list(tmp_population)

        # Algorithm 2 - 4: P(i)=fe/FE*P0;
        P_i = P_0 * (fe / FE)
        print(f"[ranking gen fe={fe}] P_i={P_i:.4f} (P_0={P_0}, fe/FE={fe}/{FE}={fe/FE:.4f})")

        # Algorithm 2 - 3: for i=1:NP do - Bubble sorting
        for i in range(N_P):
            # Algorithm 2 - 5: for j=1:|T| − 1 do
            for j in range(len(T)-1):
                # feasible_j  = self.FC[j]   == 0
                # feasible_j1 = self.FC[j+1] == 0

                swap = False

                """ Original Algorithm 2"""
                U = self.ranking_rng.uniform(0, 1)
                # Algorithm 2 - 6: if U(0,1)>>P(i) then
                if U > P_i:
                    # Algorithm 2 -7: if SU  j >SU  j+1 then
                    if self.FO[j] > self.FO[j+1]:
                        swap = True
                else:
                    # Algorithm 2 - 12: if SC  j >SC  j+1 then
                    if self.FC[j] > self.FC[j+1]: 
                        swap = True

                # if feasible_j and feasible_j1:
                # # Both feasible → prefer better objective value
                #     swap = FO[j] > FO[j+1]
                # elif not feasible_j and not feasible_j1:
                #     # Both infeasible → prefer lower constraint violation
                #     swap = FC[j] > FC[j+1]
                # else:
                #     # Mixed → feasible always wins
                #     swap = not feasible_j  # j is infeasible, j+1 is feasible

                if swap:
                    # Algorithm 2 - 8: Exchange Tj and Tj+1;
                    # Algorithm 2 - 9: Exchange SU  j and SU  j+1, exchange SC  j and SC  j+1;
                    T[j],  T[j+1]  = T[j+1],  T[j]
                    self.FO[j], self.FO[j+1] = self.FO[j+1], self.FO[j]
                    self.FC[j], self.FC[j+1] = self.FC[j+1], self.FC[j]
        
        # Algorithm 2 - Output: T with the first NP solutions.
        return T[:N_P]

    @staticmethod
    def assess_pareto_dominance(x: Individual, y: Individual) -> bool:
        """
        Returns True if x Pareto dominates y, False otherwise.
        Individual $x$ is not worse than individual $y$ in any of the considered objectives. 
        Individual $x$ is strictly better than individual $y$ in at least one of the considered objectives.
        """
        return (x.accuracy > y.accuracy and x.runtime <= y.runtime and x.cost <= y.cost) or \
            (x.accuracy >= y.accuracy and x.runtime < y.runtime and x.cost <= y.cost) or \
            (x.accuracy >= y.accuracy and x.runtime <= y.runtime and x.cost < y.cost)
    
    def assess_worst_observation(self, current_worst_observation: Individual, population: list[Individual]) -> Individual:
        if current_worst_observation is None:
            for individual in population:
                if individual.config.compute_feasibility():
                    if current_worst_observation is None or GenerationManager.assess_pareto_dominance(current_worst_observation, individual):
                        current_worst_observation = individual
            return current_worst_observation
        
        for individual in population:
            if individual.config.compute_feasibility() and GenerationManager.assess_pareto_dominance(current_worst_observation, individual):
                current_worst_observation = individual
        return current_worst_observation

    @property
    def GENE_RANGES(self) -> list[int]:
        return [
            len(ConfigurationSet._num_inference_steps_values),
            len(ConfigurationSet._resolution_values),
            len(ConfigurationSet._scheduler_values),
            len(ConfigurationSet._num_generated_images_values),
            # Cloud parameters
            len(ConfigurationSet._generator_vcpus_values),
            len(ConfigurationSet._generator_gpu_type),
            len(ConfigurationSet._evaluator_vcpus_values),
            len(ConfigurationSet._evaluator_gpu_type),
            len(ConfigurationSet._compute_values),
            len(ConfigurationSet._storage_type_values)
        ]

    def _encode_chromosome(self, cfg: ConfigurationSetAWS) -> list[int]:
        """
        Map a ConfigurationSet to a list of gene indices.
        Genes 5-9: cloud parameters.
        Each gene is the index of the parameter value within its allowed list.
        Non-grid values are snapped to the nearest allowed value.
        """
        steps_vals = ConfigurationSet._num_inference_steps_values
        res_vals   = ConfigurationSet._resolution_values
        compute_vals = ConfigurationSet._compute_values

        def nearest_idx(val: float, vals: list) -> int:
            return min(range(len(vals)), key=lambda i: abs(vals[i] - val))

        sched_raw = cfg._scheduler
        if isinstance(sched_raw, str):
            sched_idx = ConfigurationSet._SCHED_STR_TO_IDX.get(sched_raw, 0)
        else:
            sched_idx = int(sched_raw) if sched_raw is not None else 0

        return [
            # Diffusion hyperparameters
            nearest_idx(cfg.get_num_inference_steps(), steps_vals),
            nearest_idx(cfg.get_resolution(),           res_vals),
            sched_idx,
            # N synthetic images
            nearest_idx(cfg.get_num_generated_images(),
                        ConfigurationSet._num_generated_images_values),
            # Cloud parameters
            nearest_idx(cfg._generator_vcpus, ConfigurationSet._generator_vcpus_values),
            int(cfg._generator_gpu_type) % len(ConfigurationSet._generator_gpu_type),
            nearest_idx(cfg._evaluator_vcpus, ConfigurationSet._evaluator_vcpus_values),
            int(cfg._evaluator_gpu_type) % len(ConfigurationSet._evaluator_gpu_type),
            nearest_idx(cfg.get_compute_units(), compute_vals),
            int(cfg._storage_type)        % len(ConfigurationSetAWS._storage_type_values),
        ]

    def _decode_chromosome(self, genes: list[int]) -> ConfigurationSetAWS:
        """Reconstruct a ConfigurationSet from a list of 9 gene indices."""
        return ConfigurationSetAWS(
            num_inference_steps=ConfigurationSet._num_inference_steps_values[genes[0]],
            resolution=ConfigurationSet._resolution_values[genes[1]],
            scheduler=genes[2],
            num_generated_images=ConfigurationSet._num_generated_images_values[genes[3]],
            # Cloud parameters
            generator_vcpus=ConfigurationSet._generator_vcpus_values[genes[4]],
            generator_gpu_type=genes[5],
            evaluator_vcpus=ConfigurationSet._evaluator_vcpus_values[genes[6]],
            evaluator_gpu_type=genes[7],
            compute_units=ConfigurationSet._compute_values[genes[8]],
            storage_type=genes[9],
        )

    def _correct_genes(self, genes: list[int]) -> list[int]:
        """Clamp every gene to its valid index range (modular wrap)."""
        return [g % self.GENE_RANGES[i] for i, g in enumerate(genes)]

    def _two_point_crossover(self, g1: list[int], g2: list[int]) -> tuple[list[int], list[int]]:
        """
        Two-point crossover on chromosomes g1 and g2.
        Two cut points are chosen uniformly at random; the segment between them
        is swapped to produce two offspring. Pc = 1.
        """
        n = len(g1)
        pt1, pt2 = sorted(self.crossover_rng.sample(range(n + 1), 2))
        child1 = g1[:pt1] + g2[pt1:pt2] + g1[pt2:]
        child2 = g2[:pt1] + g1[pt1:pt2] + g2[pt2:]
        return child1, child2

