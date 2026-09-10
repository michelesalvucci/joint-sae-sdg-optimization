

# SAEA architecture

The Surrogate-Assisted Evolutionary Algorithm (SAEA) that drives the joint optimization of the
synthetic-data-generation (SDG) pipeline and its cloud deployment lives in [src/sae](../src/sae).
It implements the surrogate-assisted evolutionary loop described in Gu et al. (2022), adapted to
jointly search over model/pipeline parameters (diffusion steps, resolution, scheduler, number of
generated images) and cloud infrastructure parameters (instance sizes, GPU type, compute units,
storage tier).

The algorithmic core (`SaeAlgorithm`, `GenerationManager`, `SurrogateModel`, `Lhs`) is written as a
set of generic classes parameterized over the concrete configuration/entity types (see
[Extendability](#extendability) below); today they are instantiated for the AWS-backed joint,
model-only and cloud-only search spaces, but the abstractions themselves are cloud- and
problem-agnostic.

## Module layout

| Module | Responsibility |
| --- | --- |
| [sae_algorithm.py](../src/sae/sae_algorithm.py) | `SaeAlgorithm[T, U, D]`: generic base class orchestrating the SAEA main loop (`start`, `resume`, `iteration`); initial LHS-based design, surrogate training, offspring generation, ranking, model management, checkpointing and termination. |
| [aws_joint_sdg_sae_algorithm.py](../src/sae/aws_joint_sdg_sae_algorithm.py), [aws_mo_sdg_sae_algorithm.py](../src/sae/aws_mo_sdg_sae_algorithm.py), [aws_co_sdg_sae_algorithm.py](../src/sae/aws_co_sdg_sae_algorithm.py) | Concrete AWS instantiations of `SaeAlgorithm` for the joint, model-only and cloud-only search spaces (CSV writers, template generation, resume/decode wiring). |
| [generation_manager/generation_manager.py](../src/sae/generation_manager/generation_manager.py) | `GenerationManager[T]` and `Individual`: offspring generation (crossover/mutation over the encoded chromosome), SPEA2-based fitness computation (`calculate_fitness_objectives`), constraint-violation scoring (`calculate_fitness_constraints`), the improved stochastic ranking (`ranking`) and Pareto dominance checks (`assess_pareto_dominance`). |
| [surrogate_models/surrogate_models.py](../src/sae/surrogate_models/surrogate_models.py) | `SurrogateModel[T]`: three Random Forest regressors (accuracy, runtime, cost) used to cheaply estimate the objectives of a configuration, plus `get_rmse` for error estimation used by model management. [aws_joint_sdg_linear_surrogate_model.py](../src/sae/surrogate_models/aws_joint_sdg_linear_surrogate_model.py) swaps in `LinearRegression` estimators, illustrating that the ML model class behind each objective is itself a pluggable detail. |
| [lhs/lhs.py](../src/sae/lhs/lhs.py) | `Lhs[T]`: Latin Hypercube Sampling of the initial training set used to bootstrap the surrogate models before the evolutionary loop starts. |
| [parameters.py](../src/sae/parameters.py) | Algorithm constants (checkpoint/log paths, `RMSE_REDUCTION`, `MAX_CONSECUTIVE_NO_CANDIDATES`), benchmark parameters (`GENERATOR_SEED`, `CLASSES`) and the practitioner-baseline defaults used for comparison runs. |
| [monitoring/](../src/sae/monitoring) | `RunLogger`, `ChartTracker` and CSV writers used to persist run logs, plots, candidates and the Pareto front. |
| [main.py](../src/sae/main.py) | CLI entry point (`start`/`resume` subcommands) used to drive the algorithm across the offline expensive-evaluation cycle. |
| [entity/configuration_set.py](../src/entity/configuration_set.py), [entity/sdg_configuration_set.py](../src/entity/sdg_configuration_set.py), [entity/aws_sdg_configuration_set.py](../src/entity/aws_sdg_configuration_set.py) | `ConfigurationSet` (generic optimization-problem base, feasibility/constraint-violation contract), `SdgConfigurationSet` (adds the SDG model/pipeline dimensions) and `AwsSdgConfigurationSet` (adds the AWS cloud dimensions). See [Extendability](#extendability). |

## Algorithm loop

The loop implemented by `SaeAlgorithm` (`start` → repeated `iteration`/`resume` cycles → `_terminate`)
mirrors Algorithm 1 in Gu et al. (2022):

1. **Initial design** (`start`): the population is bootstrapped from an LHS-sampled, real-evaluated
   dataset (feasible configurations only); the surrogate models are fit on it and the initial Pareto
   front is computed.
2. **Offspring generation** (`GenerationManager.generate_offspring`): two-point crossover and
   bounded mutation over the gene-encoded configuration (`_encode_chromosome`/`_decode_chromosome`),
   using independent, seeded RNG streams for crossover, mutation, ranking and parent sampling to keep
   runs reproducible.
3. **Surrogate evaluation** (`__offspring_surrogate_evaluation`): offspring are scored by the Random
   Forest surrogates instead of being expensively evaluated.
4. **Fitness & ranking**: SPEA2-style fitness (`calculate_fitness_objectives`) and constraint-violation
   scores (`calculate_fitness_constraints`) are computed for the combined parent+offspring population,
   then combined via the improved stochastic ranking (`ranking`, Algorithm 2) that smoothly blends
   objective-fitness and constraint-fitness as the evaluation budget `fe/FE` is consumed.
5. **Model management** (`__model_management`, Algorithm 3): candidates are penalized by the current
   surrogate RMSE and only those that still dominate the existing Pareto front are selected for real
   (expensive) evaluation, avoiding wasted evaluation budget on surrogate over-optimism.
6. **Resume**: once real evaluations are available, `resume` retrains the surrogate on them, updates
   the Pareto front and archive, and either loops back into `iteration` or terminates once the
   evaluation budget `FE` is exhausted.

## Limitation
The algorithm loop includes a manual step between candidate selection and `resume`: users run the selected configurations on the cloud and manually collect the resulting objective values before providing them to the optimizer for retraining. This workflow intentionally retains human oversight of the generated configurations and their executions; however, it can expose the process to transcription or output-association errors. One such error affected a record from the joint optimization, as documented in Section 2.2 of [aws_sdg_outputs.md](aws_sdg_outputs.md).

Future work could automate this stage by directly executing the required cloud resources and collecting the resulting measurements programmatically, then updating the evaluated-candidate dataset consumed by `resume`. This would reduce manual handling while preserving the possibility of human review and validation. Any future automation should also account for cloud-instance availability waiting times by subtracting them from the calculated end-to-end pipeline runtime, as documented in [aws_sdg_outputs.md](aws_sdg_outputs.md), so that infrastructure provisioning delays do not bias the runtime objective.

# Synthetic Data (AWS)
See [synthetic_datset_images.md](synthetic_dataset_images.md)

# Analysis
[src/analysis](../src/analysis) hosts the evaluation scripts used to compare optimization strategies
and to validate the surrogate models and cost model, independently of the SAEA main loop. It is
organized into four logical areas:

- **Set-level metrics evaluation on final Pareto sets of the compared strategies**
  ([analysis/set-level-metrics](../src/analysis/set-level-metrics)): hypervolume, epsilon indicator and
  inverted generational distance computations (`hypervolume.py`, `epsilon_indicator.py`,
  `inverted_generational_distance.py`) over the normalized objective space, sharing common front-loading
  and normalization utilities in `common.py`.
- **Pareto dominance criterion on final Pareto sets of the compared strategies**
  ([dominance_criterion.py](../src/analysis/dominance_criterion.py)): checks, for pairs of strategies,
  whether every individual in one strategy's Pareto set is dominated by at least one individual of the
  other, reusing `GenerationManager.assess_pareto_dominance`.
- **Ablation on the surrogate model** ([analysis/surrogate_model](../src/analysis/surrogate_model)):
  compares the default Random Forest surrogate against the linear-regression variant
  (`evaluate_random_forest_surrogate.py`, `evaluate_linear_model_surrogate.py`) by measuring rank
  correlation between surrogate and real evaluations on held-out data (`_surrogate_evaluation.py`).
- **Sensitivity analysis on cost** ([analysis/cost_sensitivity_analysis](../src/analysis/cost_sensitivity_analysis)):
  validates the cost estimator against ground-truth cloud costs (`cost_estimate.csv`) using MAPE and
  rank-correlation metrics (Spearman, Kendall) in `cost_sensitivity_analysis.py`.

# AWS
[aws/config_to_iac.py](../src/aws/config_to_iac.py) converts an `AwsSdgConfigurationSet` (an
`Individual`'s configuration) into a deployable CloudFormation template (`config_to_cloudformation`),
provisioning the generator/evaluator ECS tasks, Step Functions state machine, storage (S3 or EFS) and
cost-allocation tags described under [Tests](#tests) below. The same conversion pattern can be
implemented for another cloud provider by adding a sibling `<provider>/config_to_iac.py` module that
consumes the provider-specific `ConfigurationSet` subclass (see `AzureSdgConfigurationSet` below).

# Extendability

The `entity` and `sae` packages are deliberately split into a generic, problem-agnostic layer and a
set of concrete instantiations, so that the same algorithm implementation can be reused across cloud
providers and across optimization problems without modification. This follows the Open/Closed
Principle (SOLID): `SaeAlgorithm`, `GenerationManager`, `SurrogateModel` and `Lhs` are open for
extension via new `ConfigurationSet`/regressor subclasses, but closed for modification: new cloud
providers or search spaces are added without possibly editing these core classes. The [UML-SAEA
class-diagram](../docs/UML-SAEA-class-diagram.png) report makes these extension and implementation relationships explicit by showing the
inheritance chain from the generic `ConfigurationSet`/algorithm abstractions to the AWS-specific
concrete classes and their implementation of the shared optimization loop.

## Extending to other cloud providers

[entity/configuration_set.py](../src/entity/configuration_set.py) defines `ConfigurationSet`, the
abstract contract for any optimizable configuration (feasibility/constraint-violation scoring,
chromosome encoding/decoding, dimension bounds). [entity/sdg_configuration_set.py](../src/entity/sdg_configuration_set.py)
specializes it with the SDG model/pipeline dimensions (diffusion steps, resolution, scheduler, number
of generated images) that are shared by every cloud provider. Each cloud provider then only has to
extend `SdgConfigurationSet` with its own infrastructure dimensions and constraint rules:
[entity/aws_sdg_configuration_set.py](../src/entity/aws_sdg_configuration_set.py) (`AwsSdgConfigurationSet`)
implements the AWS instance/GPU/storage catalog used today, and
[entity/azure_sdg_configuration_set.py](../src/entity/azure_sdg_configuration_set.py)
(`AzureSdgConfigurationSet`) is the scaffolded extension point for Azure: it already sits in the
class hierarchy so that adding Azure support is a matter of filling in its cloud-specific dimensions,
constraints and a matching `config_to_iac` module, without touching `SaeAlgorithm`,
`GenerationManager`, `SurrogateModel` or `Lhs`.

## Extending to other joint optimization problems

`SaeAlgorithm`, `GenerationManager`, `SurrogateModel` and `Lhs` are generic classes parameterized over
the configuration/entity type they operate on:

- `SaeAlgorithm[T: GenerationManager, U: SurrogateModel, D: ConfigurationSet]` ([sae_algorithm.py](../src/sae/sae_algorithm.py))
- `GenerationManager[T: ConfigurationSet]` ([generation_manager/generation_manager.py](../src/sae/generation_manager/generation_manager.py))
- `SurrogateModel[T: ConfigurationSet]` ([surrogate_models/surrogate_models.py](../src/sae/surrogate_models/surrogate_models.py))
- `Lhs[T: ConfigurationSet]` ([lhs/lhs.py](../src/sae/lhs/lhs.py))

None of these classes reference the SDG/AWS domain directly, they only depend on the `ConfigurationSet`
contract (dimensions, feasibility, encode/decode) and on the three objectives (accuracy, runtime, cost)
tracked by `Individual`. A new joint optimization problem involving cloud deployment can therefore be
implemented by providing a new `ConfigurationSet` subclass and a matching set of thin subclasses of the
four generic classes above (mirroring how `AwsJointSdgSaeAlgorithm`/`AwsMoSdgSaeAlgorithm`/
`AwsCoSdgSaeAlgorithm` each restrict the chromosome to a subset
of the joint search space while reusing the exact same evolutionary loop, ranking and model-management
logic).

Because the three objectives are fixed (_accuracy_, _runtime_, _cost_), the surrogate itself is also
swappable independently of the search space: `SurrogateModel` is built around three regressors, one per
objective, and any regressor implementing `fit`/`predict` can be substituted (as demonstrated by
[surrogate_models/aws_joint_sdg_linear_surrogate_model.py](../src/sae/surrogate_models/aws_joint_sdg_linear_surrogate_model.py)
(`AwsJointSdgLinearModelSurrogate`), which replaces the default Random Forests with `LinearRegression`
estimators while reusing `predict`/`get_rmse` unchanged).

## Limitation

The synthetic-dataset generation/evaluation pipeline itself ([synthetic_dataset/](../src/synthetic_dataset))
is not abstracted behind a provider-agnostic interface: it is currently implemented only against AWS
(ECS generator/evaluator tasks, S3/EFS storage). Extending to another cloud provider therefore requires
porting this pipeline in addition to adding the `ConfigurationSet`/`config_to_iac` extensions described
above.

# Tests

Run the test suite from the project root with the project environment activated:

```bash
source .venv/bin/activate
python -m pytest
```

Automated tests live under [test/](../test) and are run with `pytest` (see [pytest.ini](../pytest.ini),
`testpaths = test`). The suite is organized around two main areas: end-to-end SAEA regression tests
and focused unit tests for the optimizer and AWS IaC generation.

## Integration tests - SAEA process

[test/sae/test_sae_algorithm.py](../test/sae/test_sae_algorithm.py) exercises the full `SaeAlgorithm`
workflow (`start`, `resume`, `iteration`) with a deterministic surrogate stub and CSV fixtures in
[test/sae/fixtures](../test/sae/fixtures). The tests cover initialization from LHS data, deterministic
reproduction, FE-budget updates, Pareto archive behavior, no-improvement termination, baseline
variants, and RMSE-based model filtering.

## Unit tests

### Ranking strategy and Pareto dominance ([test_generation_manager.py](../test/sae/test_generation_manager.py))

These checks validate the core evolutionary logic: offspring generation, SPEA2 fitness, stochastic
ranking, Pareto dominance, and encoding/decoding for the model-only and cloud-only baselines.

### Model management based on RMSE

The RMSE-based model-management tests verify that surrogate error penalties are applied before
Pareto dominance checks, preventing weak candidates from surviving the archive update.

### Config-to-IaC generation ([test_config_to_iac.py](../test/aws/test_config_to_iac.py))

These tests ensure that `aws.config_to_iac.config_to_cloudformation` generates the expected
CloudFormation templates, forwards runtime settings correctly, scales parallel work with compute units,
selects EFS when required, and preserves evaluator configuration and tagging consistency.

Beyond the resource templating checked above, every generated resource (ECS cluster, Lambda
functions, EC2/ASG instances, networking, storage) is tagged via
[aws/resources/tags.py](../src/aws/resources/tags.py) with both cost-allocation tags
(`get_cost_tags`, keyed on the encoded configuration) and organizational tags (`get_iu_tags`, e.g.
`iu:cost-center`, `iu:cost-allocation-type`), so that per-configuration cloud spend can be attributed
during the optimization run.