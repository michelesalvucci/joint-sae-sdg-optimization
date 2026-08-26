from pathlib import Path
from typing import override
import pandas as pd
import sys
from generation_manager.generation_manager import Individual
from generation_manager.aws_co_sdg_generation_manager import AwsCoSdgGenerationManager
from sae_algorithm import SaeAlgorithm
from monitoring.aws_sdg_file_manager import generate_templates
sys.path.append(str(Path(__file__).resolve().parent))
from entity.aws_co_sdg_configuration_set import AwsCoSdgConfigurationSet
from entity.aws_sdg_configuration_set import AwsSdgConfigurationSet
from sae.parameters import GENERATOR_SEED, EVALUATOR_SEED
from sae.monitoring.aws_sdg_file_manager import write_candidates_to_csv, write_pareto_front_to_csv
from sae.surrogate_models.aws_co_sdg_surrogate_models import AwsCoSdgSurrogateModel


class AwsCoSdgSaeAlgorithm(SaeAlgorithm[AwsCoSdgGenerationManager, AwsCoSdgSurrogateModel, AwsCoSdgConfigurationSet]):

    @override
    def _resume_configuration_set(self, row: pd.Series) -> AwsSdgConfigurationSet:
        return AwsSdgConfigurationSet(**{k: v for k, v in row.to_dict().items() if k in AwsSdgConfigurationSet.get_dimensions().keys()})

    @override
    def _generate_templates(self, measurable_candidates: list[Individual]):
        generate_templates(measurable_candidates, generator_seed=GENERATOR_SEED, evaluator_seed=EVALUATOR_SEED)

    @override
    def _write_pareto_front_to_csv(self, pareto_front: list[Individual]) -> Path:
        return write_pareto_front_to_csv(pareto_front)

    @override
    def _write_candidates_to_csv(self, candidates: list[Individual], generation: int) -> Path:
        return write_candidates_to_csv(candidates, generation)

    @override
    def surrogate_model(self, random_state: int) -> AwsCoSdgSurrogateModel:
        return AwsCoSdgSurrogateModel(random_state=random_state)

    @override
    def generation_manager(self, crossover_seed: int, mutation_seed: int, ranking_seed: int,
                   parent_sampler_seed: int) -> AwsCoSdgGenerationManager:
        return AwsCoSdgGenerationManager(crossover_seed=crossover_seed, mutation_seed=mutation_seed, ranking_seed=ranking_seed,
                                 parent_sampler_seed=parent_sampler_seed)

    @override
    def configuration_set_cls(self) -> type[AwsCoSdgConfigurationSet]:
        return AwsCoSdgConfigurationSet
