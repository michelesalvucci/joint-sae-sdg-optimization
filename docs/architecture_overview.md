

# SAEA architecture

The Surrogate-Assisted Evolutionary Algorithm (SAEA) that drives the joint optimization of the
synthetic-data-generation (SDG) pipeline and its cloud deployment lives in [src/sae](../src/sae).
It implements the surrogate-assisted evolutionary loop described in Gu et al. (2022), adapted to
jointly search over model/pipeline parameters (diffusion steps, resolution, scheduler, number of
generated images) and cloud infrastructure parameters (instance sizes, GPU type, compute units,
storage tier).

## Module layout

| Module | Responsibility |
| --- | --- |
| [sae_algorithm.py](../src/sae/sae_algorithm.py) | `SaeAlgorithm`: orchestrates the SAEA main loop (`start`, `resume`, `iteration`) — initial LHS-based design, surrogate training, offspring generation, ranking, model management, checkpointing and termination. |
| [generation_manager.py](../src/sae/generation_manager.py) | `GenerationManager` and `Individual`: offspring generation (crossover/mutation over the encoded chromosome), SPEA2-based fitness computation (`calculate_fitness_objectives`), constraint-violation scoring (`calculate_fitness_constraints`), the improved stochastic ranking (`ranking`) and Pareto dominance checks (`assess_pareto_dominance`). |
| [surrogate_models.py](../src/sae/surrogate_models.py) | `SurrogateModel`: three Random Forest regressors (accuracy, runtime, cost) used to cheaply estimate the objectives of a configuration, plus `get_rmse` for error estimation used by model management. |
| [lhs_sampler.py](../src/sae/lhs_sampler.py) | Latin Hypercube Sampling of the initial training set used to bootstrap the surrogate models before the evolutionary loop starts. |
| [parameters.py](../src/sae/parameters.py) | Algorithm constants (checkpoint/log paths, `RMSE_REDUCTION`, `MAX_CONSECUTIVE_NO_CANDIDATES`) and the practitioner-baseline defaults used for comparison runs. |
| [baselines/](../src/sae/baselines) | `model_only` and `cloud_only` variants that restrict the chromosome to a subset of dimensions (model-only or cloud-only search space), reusing the same `SaeAlgorithm`/`GenerationManager` base classes. |
| [monitoring/](../src/sae/monitoring) | `RunLogger`, `ChartTracker` and CSV writers used to persist run logs, plots, candidates and the Pareto front. |
| [main.py](../src/sae/main.py) | CLI entry point (`start`/`resume` subcommands) used to drive the algorithm across the offline expensive-evaluation cycle. |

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

# Synthetic Data (AWS)
See [synthetic_datset_images.md](synthetic_dataset_images.md)

# AWS
TODO
-- conversion from Indiviudal configuration to IaC file ready to be run and measured on AWS cloud. Similar module can be implemented for other cloud providers (e.g. Azure) extending corresponding classes

# extendability
-- notes on extendablity (TODO: after Configuration refactoring)
-- can extend to other cloud provider
-- can extend beyond the current optimization problem to other joint optimization problems with cloud, thanks to generics patterns
-- limitation: synthetic dataset not extendable (only AWS)

# Tests

Run the test suite from the project root with the project environment activated:

```bash
source .venv/bin/activate
python -m pytest
```

---

Automated tests live under [test/](../test) and are run with `pytest` (see [pytest.ini](../pytest.ini),
`testpaths = test`). Tests are split into **integration tests** of the end-to-end SAEA process
(`test/sae/test_sae_algorithm.py`) and **unit tests** of individual algorithmic building blocks
(`test/sae/test_generation_manager.py`, `test/aws/test_config_to_iac.py`).

## Integration tests — SAEA process

[test/sae/test_sae_algorithm.py](../test/sae/test_sae_algorithm.py) exercises `SaeAlgorithm.start`,
`resume` and `iteration` end-to-end, with the Random Forest surrogate replaced by a deterministic
`TestSurrogate` stub (fixed predictions, no `sklearn` training — see
[test/sae/common_fixtures.py](../test/sae/common_fixtures.py)) and CSV fixtures under
[test/sae/fixtures](../test/sae/fixtures) standing in for LHS samples and real-evaluated candidates.
Covered scenarios:

- **Initial design from an LHS file** — `test_start_initializes_state_from_lhs_file` verifies that
  infeasible rows are dropped, `fe`/`cumulative_cost` are accumulated only from feasible rows, and the
  initial Pareto front is correctly derived from the population.
- **Determinism** — `test_start_is_deterministic` runs `start` twice with identical seeds and asserts
  that the generated candidates (config, accuracy, runtime, cost) are byte-for-byte identical,
  guaranteeing reproducibility of the evolutionary loop.
- **Resume and evaluation-budget advancement** — `test_resume_and_fe_advances` and
  `test_resume_and_terminates` check that `fe` advances by the number of real-evaluated candidates,
  that the surrogate is retrained on them, that the Pareto front/archive are updated, and that the
  algorithm correctly branches into another `iteration()` or into `_terminate()` depending on whether
  `fe` has reached `FE`.
- **Iteration with real-evaluation candidates** — `test_iteration_writes_candidates_when_offspring_dominate`
  checks that dominating offspring are written out via `write_candidates_to_csv`/`write_pareto_front_to_csv`
  and that AWS template generation is triggered.
- **Iteration with no candidates** — `test_iteration_with_no_candidates` checks the "no improvement"
  branch: generation/`consecutive_no_candidates` counters are incremented and, once
  `MAX_CONSECUTIVE_NO_CANDIDATES` is reached, `_terminate()` is invoked.
- **Baseline variants** — `test_start_extends_to_baselines_with_different_dimensions` (parametrized
  over `ModelOnlySaeAlgorithm`/`CloudOnlySaeAlgorithm`) verifies that the same pipeline runs unmodified
  for chromosomes shorter than the full 10-gene joint search space.
- **Model management** (`TestModelManagement` class) — unit-style tests scoped to
  `SaeAlgorithm.__model_management` (Algorithm 3) that verify:
  - the RMSE-based penalty is applied to non-Pareto candidates and still-dominating candidates are
    kept (`test_applies_rmse_penalty_and_keeps_still_dominating_candidates`);
  - the penalty can flip a borderline candidate to dominated and thus dropped
    (`test_rmse_penalty_can_flip_a_borderline_candidate_to_dominated`);
  - with an empty Pareto front, all valid candidates are admitted
    (`test_empty_pareto_front_admits_all_valid_candidates`).

## Unit tests — individual functions

### Ranking strategy and Pareto dominance ([test_generation_manager.py](../test/sae/test_generation_manager.py))

- `TestGenerateOffspringDeterminism` — same seeds produce identical offspring, different seeds
  diverge, and offspring count matches population size (including odd-sized populations).
- `TestCalculateFitnessObjectives` — SPEA2 fitness (`calculate_fitness_objectives`): dominance
  strictly lowers fitness, dominance chains preserve relative ordering, identical individuals get
  equal fitness, and among mutually non-dominated individuals the more isolated one (density term)
  is favored.
- `TestCalculateFitnessConstraints` — constraint-violation scoring (`calculate_fitness_constraints`):
  no violation reuses the configuration's baseline constraint score; cost/accuracy/runtime violations
  are penalized proportionally to the excess/shortfall; the runtime threshold is inclusive
  (`>=` triggers a violation); violations across dimensions are additive; and a configuration's own
  baseline constraint violations (e.g. incompatible storage/compute combinations) are folded in.
- `TestRanking` — the improved stochastic ranking (`ranking`): pure objective-driven ordering when
  `P_i = 0`, pure constraint-driven ordering when `P_i = 1`, and a weighted combination of objective
  and constraint fitness for intermediate `P_i`.
- `TestAssessParetoDominance` — `GenerationManager.assess_pareto_dominance`: strict dominance in all
  objectives, no self-dominance between identical individuals, no dominance when one objective is
  worse, and dominance when equal in two dimensions but strictly better
  in the third.

### Model management based on RMSE

Covered by the `TestModelManagement` class described above (in
[test_sae_algorithm.py](../test/sae/test_sae_algorithm.py)), which exercises
`SurrogateModel.get_rmse` (accuracy/runtime/cost RMSE, in both log- and original-space for
runtime/cost) as consumed by `SaeAlgorithm.__model_management` to penalize surrogate predictions
before checking Pareto dominance against the existing archive.

### Config-to-IaC generation ([test_config_to_iac.py](../test/aws/test_config_to_iac.py))

Unit tests for `aws.config_to_iac.config_to_cloudformation`, which turns a `ConfigurationSetAWS` into
a deployable CloudFormation template:

- `test_config_to_cloudformation_generates_basic_s3_template` — verifies the base template shape
  (`AWSTemplateFormatVersion`, `Description`, core resources `DataBucket`/`PipelineStateMachine`/
  `ECSCluster`, and stack outputs), and that the encoded configuration identifier
  (`ConfigurationSetAWS.encode()`) is embedded in the template description. This identifier is the
  same value used as the `102307084ConfigEncoded` cost-allocation tag by
  [aws/resources/tags.py](../src/aws/resources/tags.py) (`get_cost_tags`), so this test also acts as
  a cost-allocation consistency check between the generated template and the tagging scheme.
- `test_model_environment_variables_are_forwarded_to_generator_task` — model/pipeline parameters
  (inference steps, resolution, scheduler, number of images) and the `CONFIG_ENCODED` identifier are
  correctly forwarded as container environment variables to the generator ECS task.
- `test_multiple_compute_units_enable_sharding_env_vars` and
  `test_state_machine_distributes_tasks_correctly_when_compute_units_ge_two` — verify that increasing
  `compute_units` scales the generator ASG capacity, shards the image-generation workload evenly
  across parallel Step Functions `Map` iterations, and propagates per-task indices/counts correctly.
- `test_config_to_cloudformation_uses_efs_resources_when_selected` — verifies storage-tier branching:
  selecting the EFS storage type provisions `EFSFileSystem` instead of `DataBucket`/S3 outputs.
- `test_evaluator_instance_properties_are_forwarded_to_evaluator_task` — verifies evaluator instance
  sizing (CPU/memory) and environment variables (storage type, config-encoded id, split seed, image
  count, resolution) are correctly forwarded to the evaluator/trainer ECS task.

Beyond the resource templating checked above, every generated resource (ECS cluster, Lambda
functions, EC2/ASG instances, networking, storage) is tagged via
[aws/resources/tags.py](../src/aws/resources/tags.py) with both cost-allocation tags
(`get_cost_tags`, keyed on the encoded configuration) and organizational tags (`get_iu_tags`, e.g.
`iu:cost-center`, `iu:cost-allocation-type`), so that per-configuration cloud spend can be attributed
during the optimization run.