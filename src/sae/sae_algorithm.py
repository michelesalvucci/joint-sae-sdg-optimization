from abc import abstractmethod
import pickle
from pathlib import Path
import pandas as pd

import sys
from monitoring.run_logger import RunLogger
from monitoring.chart_tracker import ChartTracker
from generation_manager.generation_manager import GenerationManager, Individual
from parameters import CHECKPOINT_DIR, RMSE_REDUCTION, MAX_CONSECUTIVE_NO_CANDIDATES, OFFLINE_EXECUTION
from surrogate_models.surrogate_models import SurrogateModel
sys.path.append(str(Path(__file__).resolve().parent))
from entity.configuration_set import ConfigurationSet


class SaeAlgorithm[T: GenerationManager, U: SurrogateModel, D: ConfigurationSet]:

    def __init__(self, state: dict = {}) -> None:
        self.state = state

    def __model_management(self, run_logger: RunLogger, population: list[Individual], surrogate_model: U, pareto_front: list[Individual]) -> list[Individual]:
        """
            Algorithm 3 - Gu et al. 2022, p. 2706.
            Return promising individuals to be real evaluated (expensive evaluation) based on the current surrogate error estimation.

            population (T)
        """

        # Clone population
        Q = [Individual(config=ind.config, accuracy=ind.accuracy, runtime=ind.runtime, cost=ind.cost, accuracy_violation=ind.accuracy_violation, cost_violation=ind.cost_violation, runtime_violation=ind.runtime_violation) for ind in population]

        # Algorithm 3 - 1: Set Tn empty
        T_n = [] # individuals to be real evaluated (expensive evaluation)

        # Algorithm 3 - 3: Estimate error of m RF models, denoting as E.
        accuracy_rmse, runtime_rmse, cost_rmse, runtime_rmse_orig, cost_rmse_orig = surrogate_model.get_rmse()
        run_logger.log_surrogate_accuracy(accuracy_rmse, runtime_rmse, cost_rmse, runtime_rmse_orig, cost_rmse_orig)

        # Algorithm 3 - 4: Modify T based on E, denoting as TE.
        T_E = []
        for individual in Q:
            if any(individual.config.encode() == p.config.encode() for p in pareto_front):
                continue
            if individual.accuracy is None or individual.runtime is None or individual.cost is None:
                continue
            individual.accuracy = individual.accuracy - (accuracy_rmse * RMSE_REDUCTION)
            individual.runtime = individual.runtime + (runtime_rmse_orig * RMSE_REDUCTION)
            individual.cost = individual.cost + (cost_rmse_orig * RMSE_REDUCTION)

            T_E.append(individual)

        # 5: for i=1: NP do
        # 6: if TEi dominates TRn then
        for i in T_E:
            dominates = True
            for j in pareto_front:
                if i != j and GenerationManager.assess_pareto_dominance(j, i):
                    dominates = False
                    break
            if dominates and i not in T_n:
                T_n.append(i)

        return T_n
    
    def __update_pareto_front(self, pareto_front: list[Individual], candidates: list[Individual]) -> list[Individual]:
        """
         Remove dominated solutions
        """
        combined = pareto_front + candidates
        new_pareto_front = []
        for i in combined:
            dominates = True
            for j in combined:
                if i != j and GenerationManager.assess_pareto_dominance(j, i):
                    dominates = False
                    break
            if dominates:
                new_pareto_front.append(i)
        return new_pareto_front

    def __offspring_surrogate_evaluation(self, offspring: list[Individual], surrogate_models: U) -> list[Individual]:
        """
        Algorithm 1 - 10: CM=EvaluateRF(Models, CM);
        """
        rf_evaluated_offspring = []

        for candidate in offspring:
            """
                Important point, RF should try to predict unfeasible as well (Gu et al., 2022)
                in order to learn the boundary between feasible and unfeasible and not distort the learning with death penalties, 
                but we will not consider for selection candidates that are predicted as unfeasible.
            """
            _p_acc = surrogate_models.predict_accuracy(candidate.config)
            _p_run = surrogate_models.predict_runtime(candidate.config)
            _p_cost = surrogate_models.predict_cost(candidate.config)
            candidate.accuracy = _p_acc
            candidate.runtime = _p_run
            candidate.cost = _p_cost
            rf_evaluated_offspring.append(candidate)

        return rf_evaluated_offspring

    def __handle_duplicate_candidates(self, candidates: list[Individual], archive: list[Individual]) -> list[Individual]:
        # Delete clones within the set of candidates
        unique_candidates = []
        seen_configs = set()
        for candidate in candidates:
            config_encoding = candidate.config.encode()
            if config_encoding not in seen_configs:
                unique_candidates.append(candidate)
                seen_configs.add(config_encoding)
        candidates = unique_candidates

        # Check whether candidates are already in the archive
        archived_config_encodings = {individual.config.encode() for individual in archive}
        candidates = [
            candidate for candidate in candidates
            if candidate.config.encode() not in archived_config_encodings
        ]
        return candidates

    def _save_checkpoint(self) -> Path:
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        path = CHECKPOINT_DIR / f"checkpoint_fe{self.state['fe']}_gen{self.state['generation']}.pkl"
        with open(path, "wb") as f:
            pickle.dump(self.state, f)
        return path

    def _load_checkpoint(self, path: Path) -> dict:
        with open(path, "rb") as f:
            self.state = pickle.load(f)

    def _terminate(self):
        print("FE budget exhausted. Final archive:")
        chart_tracker: ChartTracker = self.state["chart_tracker"]
        run_logger: RunLogger = self.state["run_logger"]
        archive: list[Individual] = self.state["archive"]
        fe: int = self.state["fe"]
        surrogate_models: U = self.state["surrogate"]

        chart_tracker.plot_all()
        chart_tracker.plot_top_distributions(self.state["pareto_front"], self.configuration_set_cls())

        # Final log and cleanup
        run_logger.log_space_coverage(
            fe=fe,
            total_combinations=self.configuration_set_cls().total_combinations(),
            surrogate_evals=surrogate_models.surrogate_eval_count,
        )

        # Log the best 30 candidates by accuracy / runtime / cost
        run_logger.log_top_individuals(self.state["pareto_front"])
        run_logger.log_reference_point(self.state)
        run_logger.log_run_complete(fe, archive)
        run_logger.close()

        # Write the pareto front to a CSV file
        filtered_pareto_front = [
            ind for ind in self.state["pareto_front"]
            if ind.accuracy >= self.state["bar_A"] 
            and ind.runtime <= self.state["bar_T"]
            and ind.cost <= self.state["bar_C"]
        ]
        self._write_pareto_front_to_csv(filtered_pareto_front)

    @abstractmethod
    def _resume_configuration_set(self, row: pd.Series) -> D:
        raise NotImplementedError("Subclasses must implement _resume_configuration_set()")

    @abstractmethod
    def _generate_templates(self, measurable_candidates: list[Individual]):
        raise NotImplementedError("Subclasses must implement _generate_templates()")

    @abstractmethod
    def _write_candidates_to_csv(self, candidates: list[Individual], generation: int) -> Path:
        raise NotImplementedError("Subclasses must implement _write_candidates_to_csv()")

    @abstractmethod
    def _write_pareto_front_to_csv(self, pareto_front: list[Individual]) -> Path:
        raise NotImplementedError("Subclasses must implement _write_pareto_front_to_csv()")

    def start(self, lhs_sampled_file: Path, FE: int, crossover_seed: int, mutation_seed: int, ranking_seed,
              parent_sampler_seed, random_forest_state_seed, P_0: float = 0.45, bar_A: float = 0.37, bar_C: float = 1.5, bar_T: float = 3600,
              duplicates_reproducibility: bool = False):
        """
            P: population with the approximated objectives and constrints
            FE: maximum number of expensive exact evalautions allowed
        """
        run_logger = RunLogger()
        generation_manager = self.generation_manager(crossover_seed=crossover_seed, mutation_seed=mutation_seed, ranking_seed=ranking_seed,
                                             parent_sampler_seed=parent_sampler_seed)
        cumulative_cost = 0.0

        # Algorithm 1 - 1: Set fe=0
        fe: int = 0

        # Algorithm 1 - 2: Set Archive=[]
        archive: list[Individual] = []

        # Algorithm 1 - 3: Traindata=InitializeTDs(Td)
        # LHS sampler run offline
        lhs_samples = pd.read_csv(lhs_sampled_file)

        # Algorithm 1 - 5: fe=fe+T
        fe += len(lhs_samples[lhs_samples["feasible"] == True])

        # Algorithm 1 - 6: POP=InitializePOPs(P)
        population: list[Individual] = []
        for _, row in lhs_samples.iterrows():
            config: D = self._resume_configuration_set(row)
            ind = Individual(config=config, accuracy=row['accuracy'], runtime=row['runtime'], cost=row['cost'])
            if config.compute_feasibility():
                population.append(ind)
                cumulative_cost += row['cost']

        # Algorithm 1 - 4: Models=BuildSurrogate(Traindata)
        surrogate_models = self.surrogate_model(random_forest_state_seed)
        surrogate_models.initial_design(list(filter(lambda ind: ind.config.compute_feasibility(), population)))

        # Extract the initial Pareto front from the initial population
        pareto_front = []
        for i in population:
            dominates = True
            for j in population:
                if i != j and GenerationManager.assess_pareto_dominance(j, i):
                    dominates = False
                    break
            if dominates:
                pareto_front.append(i)

        print(f"Initial design completed: {len(population)} configurations evaluated with "f"total cost ${cumulative_cost:.4f} and total FE {fe}.")
        chart_tracker = ChartTracker(surrogate_models, population, pareto_front, initial_fe=fe,
                                     bar_A=bar_A, bar_C=bar_C, bar_T=bar_T)
        run_logger.log_space_coverage(
            fe=fe,
            total_combinations=self.configuration_set_cls().total_combinations(),
            surrogate_evals=surrogate_models.surrogate_eval_count,
        )

        self.state.update({
            "fe": fe,
            "FE": FE,
            "population": population,
            "archive": archive,
            "cumulative_cost": cumulative_cost,
            "surrogate": surrogate_models,
            "run_logger": run_logger,
            "chart_tracker": chart_tracker,
            "generation": 0,
            "generation_manager": generation_manager,
            "pareto_front": pareto_front,
            "consecutive_no_candidates": 0,
            "NP": 100, # as in Gu et al. 2022, p. 2706
            "P_0": P_0,
            "bar_A": bar_A,
            "bar_C": bar_C,
            "bar_T": bar_T,
            "duplicates_reproducibility": duplicates_reproducibility
        })

        # Algorithm 1 - 8:While fe < FE
        self.iteration()

    def resume(self, checkpoint_file: Path, candidates_evaluation_file: Path):
        self._load_checkpoint(checkpoint_file)
        fe = self.state["fe"]
        population = self.state["population"]
        archive: list[Individual] = self.state["archive"]
        cumulative_cost = self.state["cumulative_cost"]
        surrogate_models: U = self.state["surrogate"]
        run_logger: RunLogger = self.state["run_logger"]
        chart_tracker: ChartTracker = self.state["chart_tracker"]
        generation_counter = self.state["generation"]

        raw_real_evaluated_candidates = pd.read_csv(candidates_evaluation_file)

        print(f"Resumed from checkpoint: fe={fe}, gen={generation_counter}, pop={len(population)}, cost=${cumulative_cost:.4f}")

        real_evaluated_candidates = []
        batch_cost = 0.0
        for _, row in raw_real_evaluated_candidates.iterrows():
            config = self._resume_configuration_set(row)
            if config.compute_feasibility() == False:
                continue
            ind = Individual(config=config, accuracy=row['accuracy'], runtime=row['runtime'], cost=row['cost'])
            real_evaluated_candidates.append(ind)
            batch_cost += row['cost']

        cumulative_cost += batch_cost

        # Algorithm 1 - 20: Archive=UpdateArchive(Qr)
        pareto_front = self.__update_pareto_front(self.state["pareto_front"], real_evaluated_candidates)
        archive += real_evaluated_candidates

        # Algorithm 1 - 21: Models=UpdateRF(Models, Archive)
        surrogate_models.retrain(real_evaluated_candidates)

        chart_tracker.record_metrics(fe, surrogate_models, population, archive, self.state["pareto_front"], batch_cost=batch_cost, candidates=real_evaluated_candidates, P_0=self.state["P_0"], FE=self.state["FE"])
        print("$$$ Cumulative cost: ", cumulative_cost)

        # Algorithm 1 - 22: fe=fe+ |Archive|
        fe += len(real_evaluated_candidates)

        self.state.update({
            "fe": fe,
            "population": population,
            "archive": archive,
            "cumulative_cost": cumulative_cost,
            "pareto_front": pareto_front,
            "surrogate": surrogate_models,
            "run_logger": run_logger,
            "chart_tracker": chart_tracker,
            "generation": generation_counter + 1
        })

        # Algorithm 1 - 8:While fe < FE
        if fe < self.state["FE"]:
            self.iteration()
        else:
            self._terminate()

    def iteration(self):
        generation_manager: GenerationManager = self.state["generation_manager"]
        run_logger: RunLogger = self.state["run_logger"]
        chart_tracker: ChartTracker = self.state["chart_tracker"]
        surrogate_models: U = self.state["surrogate"]
        fe = self.state["fe"]
        population = self.state["population"]
        archive = self.state["archive"]
        cumulative_cost = self.state["cumulative_cost"]
        pareto_front = self.state["pareto_front"]

        run_logger.bump_generation()

        # Algorithm 1 - 9: CM=GenerateOffsprings(P);
        offspring: list[Individual] = generation_manager.generate_offspring(population)
        # Algorithm 1 - 10: CM=EvaluateRF(Models, CM);
        rf_evaluated_offspring = self.__offspring_surrogate_evaluation(offspring, surrogate_models)
        run_logger.log_surrogate_predictions(fe, rf_evaluated_offspring)

        # Algorithm 1 - 11: Q=CombinePC(POP, CM);
        Q_tmp_population: list[Individual] = population + rf_evaluated_offspring

        self.update_worst_and_ideal_values(Q_tmp_population)

        # Algorithm 1 - 12: Q=CorrectLR(Q);
        # Not needed in the present implementation

        # Algorithm 1 - 13: (FO)=CalculateFitness_objectives(Q);
        generation_manager.calculate_fitness_objectives(Q_tmp_population)

        # Algorithm 1 - 14: (FC)=CalculateFitness_constraints(Q);
        generation_manager.calculate_fitness_constraints(Q_tmp_population, self.state["bar_A"], self.state["bar_C"], self.state["bar_T"])

        # Algorithm 1 - 15: R=ImprovedStochasticRanking(FO, FC, fe, FE)
        # Algorithm 2
        R = generation_manager.ranking(Q_tmp_population, fe, self.state["FE"], self.state["NP"], self.state["P_0"])

        # Algorithm 1 - 16: if |Q| > P then  17: POP=Q(R(1:P));  18: end if
        population =  R[:self.state["NP"]] if len(R) > self.state["NP"] else R

        # Algorithm 1 - 19: Qr=CorrectError(Q)
        candidates: list[Individual] = self.__model_management(run_logger, population, surrogate_model=surrogate_models, pareto_front=pareto_front)

        if self.__duplicates_reproducibility(self.state["generation"], self.state.get("duplicates_reproducibility", False)):
            print(f"Duplicates are allowed in the population for generation {self.state['generation']} due to reproducibility requirements.")
        else:
            candidates = self.__handle_duplicate_candidates(candidates, archive)

        for candidate in candidates:
            print(f"Candidate for real evaluation: predicted accuracy={candidate.accuracy:.4f}, predicted runtime={candidate.runtime:.2f}s, predicted cost=${candidate.cost:.4f}, cost violation={candidate.cost_violation:.4f}, accuracy violation={candidate.accuracy_violation:.4f}, runtime violation={candidate.runtime_violation:.4f}")

        measurable_candidates = list(filter(lambda ind: ind.config.compute_feasibility(), candidates))

        run_logger.log_generation_stats(fe, self.state["FE"], population, archive)

        # New state
        self.state.update({
            "fe": fe,
            "population": population,
            "archive": archive,
            "cumulative_cost": cumulative_cost,
            "surrogate": surrogate_models,
            "run_logger": run_logger,
            "chart_tracker": chart_tracker,
            "pareto_front": pareto_front
        })

        if len(measurable_candidates) > 0:
            self.state["consecutive_no_candidates"] = 0
            checkpoint_file: Path = self._save_checkpoint()
            candidates_file: Path = self._write_candidates_to_csv(measurable_candidates, self.state["generation"])

            run_logger.log_required_evaluations(len(candidates), len(measurable_candidates))

            if not OFFLINE_EXECUTION:
                chart_tracker.plot_all()
                chart_tracker.plot_top_distributions(self.state["pareto_front"], self.configuration_set_cls())
                filtered_pareto_front = [
                    ind for ind in self.state["pareto_front"]
                    if ind.accuracy >= self.state["bar_A"] 
                    and ind.runtime <= self.state["bar_T"]
                    and ind.cost <= self.state["bar_C"]
                ]
                self._write_pareto_front_to_csv(filtered_pareto_front)
                self._generate_templates(measurable_candidates)
                return
            else:
                self.resume(checkpoint_file, candidates_file)
        else:
            chart_tracker.record_metrics(fe, surrogate_models, population, archive, pareto_front, batch_cost=0.0, candidates=[], P_0=self.state["P_0"], FE=self.state["FE"])

            run_logger.log_no_candidate_gen(fe)

            if self.state['consecutive_no_candidates'] + 1 >= MAX_CONSECUTIVE_NO_CANDIDATES:
                print(f"No candidates for real evaluation found for {MAX_CONSECUTIVE_NO_CANDIDATES} consecutive generations. Terminating.")
                self._terminate()
                return

            self.state.update({
                "fe": fe,
                "population": population,
                "archive": archive,
                "cumulative_cost": cumulative_cost,
                "surrogate": surrogate_models,
                "run_logger": run_logger,
                "chart_tracker": chart_tracker,
                "generation": self.state['generation'] + 1,
                "consecutive_no_candidates": self.state['consecutive_no_candidates'] + 1,
            })
            self.iteration()

    def update_worst_and_ideal_values(self, population: list[Individual]):
        worst_acc = min(ind.accuracy for ind in population if ind.accuracy is not None)
        worst_runtime = max(ind.runtime for ind in population if ind.runtime is not None)
        worst_cost = max(ind.cost for ind in population if ind.cost is not None)

        best_acc = max(ind.accuracy for ind in population if ind.accuracy is not None)
        best_runtime = min(ind.runtime for ind in population if ind.runtime is not None)
        best_cost = min(ind.cost for ind in population if ind.cost is not None)

        if self.state.get("worst_accuracy") is None or worst_acc < self.state["worst_accuracy"]:
            self.state["worst_accuracy"] = worst_acc
        if self.state.get("worst_runtime") is None or worst_runtime > self.state["worst_runtime"]:
            self.state["worst_runtime"] = worst_runtime
        if self.state.get("worst_cost") is None or worst_cost > self.state["worst_cost"]:
            self.state["worst_cost"] = worst_cost

        if self.state.get("best_accuracy") is None or best_acc > self.state["best_accuracy"]:
            self.state["best_accuracy"] = best_acc
        if self.state.get("best_runtime") is None or best_runtime < self.state["best_runtime"]:
            self.state["best_runtime"] = best_runtime
        if self.state.get("best_cost") is None or best_cost < self.state["best_cost"]:
            self.state["best_cost"] = best_cost

    @abstractmethod
    def surrogate_model(self, random_state: int) -> U:
        raise NotImplementedError("Subclasses must implement surrogate_model()")

    @abstractmethod
    def generation_manager(self, crossover_seed: int, mutation_seed: int, ranking_seed: int,
                   parent_sampler_seed: int) -> T:
        raise NotImplementedError("Subclasses must implement generation_manager()")

    @abstractmethod
    def configuration_set_cls(self) -> type[D]:
        raise NotImplementedError("Subclasses must implement configuration_set_cls()")

    def __duplicates_reproducibility(self, generation: int, duplicates_reproducibility: bool) -> bool:
        """
        Determine whether duplicates should be allowed in the population for the current generation.
        If duplicates_reproducibility is True, duplicates are allowed in the population for the first 4 generations and the 6th generation.
        After that, duplicates are not allowed.
        """
        return duplicates_reproducibility and (generation <= 4 or generation == 6)
