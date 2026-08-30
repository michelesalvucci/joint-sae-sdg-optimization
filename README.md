# SAE-based optimization of model and cloud parameters for Synthetic Dataset Generation

This repository implements a surrogate-assisted evolutionary optimization framework for jointly tuning a synthetic-data-generation (SDG) pipeline and the cloud infrastructure used to run it. The project searches for configurations that balance three competing objectives: predictive accuracy, runtime, and deployment cost.

The optimization is built around a Surrogate-Assisted Evolutionary Algorithm (SAEA), extended to the AWS-backed SDG setting and designed to support later extension to other cloud providers and optimization problems without rewriting the core evolutionary loop.

The system explores configurations spanning:
- SDG pipeline parameters such as diffusion steps, image resolution, scheduler choice, and number of generated images
- cloud deployment parameters such as instance type, GPU profile, storage configuration, and compute sizing
- optimization constraints such as minimum accuracy, runtime budget, and cost limits

The end result is a Pareto front of feasible candidates that trade off model quality against infrastructure cost and execution time.

## High-level architecture

The repository is organized as follows:

- `src`
  - `/sae`
	Core surrogate-assisted evolutionary algorithm and optimization loop. A generic SAEA core orchestrates the main optimization loop.
    - `/surrogate_models/`
    Surrogate models estimate expensive objective values cheaply.
    - `/generation_manager/`
    The generation manager evolves candidate solutions via crossover and mutation.
    - `/lhs/`
    LHS sampling creates the initial feasible design set.
  - `/entity/`
	Configuration and constraint abstractions for the optimization problem. These configuration classes encode problem-specific dimensions and constraints.
  - `/aws/`
  	AWS-specific IaC generation and cloud deployment logic.
  - `/analysis/`
      Analyses specific to the SDG problem: set-level metrics, sensitivity analysis, cost sensitivity, Pareto front/dominance utilities, and surrogate-model diagnostics used to study and report on the optimization results in the thesis.
  - `/synthetic_dataset/`
  	AWS-specific synthetic dataset generation and evaluation pipeline/benchmark.
- `results/`
	Experiment results, Pareto fronts, and run outputs. The real cloud evaluations update the archive and retrain the surrogate models. The final Pareto front is produced as the optimization output.
- `test/`
	Pytest-based regression and unit tests.
- `docs/`
	Architecture, setup, execution, and documentation artifacts.

This separation is intentional: the optimization engine is problem-agnostic, while the concrete configuration classes and cloud IaC generation logic adapt it to the SDG + AWS setting. 

## Core optimization flow

The project is organized around the following cycle:

1. Generate an initial population using Latin Hypercube Sampling (LHS)
2. Fit surrogate models on the feasible data
3. Generate offspring via mutation and crossover
4. Rank candidates using objective and constraint fitness
5. Select promising configurations for expensive real evaluation
6. Measure them on the real cloud stack
7. Retrain the surrogates and update the Pareto archive
8. Repeat until the evaluation budget is exhausted

![UML-SAEA-activity-diagram](docs/UML-SAEA-activity-diagram.png)

This is the same pattern described in the architecture notes and allows the system to reduce expensive real-world evaluations while still converging toward strong Pareto-optimal configurations.

## Extendability and design principles

The codebase is explicitly designed to be extensible:

- the optimization classes are generic and parameterized by the configuration type
- cloud-specific dimensions and constraints are separated from the generic algorithm
- extending the system to another provider or optimization problem mostly requires new configuration classes and provider-specific deployment logic
- the surrogate model abstraction is replaceable, which allows swapping regressors without changing the evolutionary loop

This is a central theme in the project documentation and is discussed in the architecture overview.

## Testing and validation

The project includes automated tests under `test/` using `pytest`.

Coverage includes:

- end-to-end SAEA workflow tests
- ranking and Pareto dominance checks
- model management and RMSE-based filtering logic
- AWS IaC generation validation

The tests validate not only the optimization process but also the generated deployment templates and configuration-to-cloud generation behavior.

## Documentation map

The documentation set in `docs/` provides the project context, operational guidance, and visual artifacts needed to understand the optimization framework end-to-end.

### Core project documentation

- `docs/architecture_overview.md` — high-level description of the SAEA architecture, module responsibilities, optimization cycle, provider abstraction, extendability, and testing strategy
- `docs/development_environment_setup.md` — Python 3.12 setup, virtual environment creation, dependency installation, and verification steps
- `docs/running_optimization_processes.md` — how to generate LHS samples, launch new optimization runs, and resume interrupted runs for the joint and baseline algorithms
- `docs/synthetic_dataset_images.md` — explanation of the synthetic dataset pipeline, generated image artifacts, and their role in the optimization loop
- `docs/aws_sdg_outputs.md` — AWS-specific outputs, generated artifacts, and deployment-oriented results produced during SDG optimization

### Architecture and design diagrams

- `docs/UML-SAEA-activity-diagram.png` — activity diagram of the surrogate-assisted evolutionary loop and real-evaluation cycle
- `docs/UML-SAEA-class-diagram.png` — class-level view of the generic optimization abstractions and AWS-specific instantiations
- `docs/UML-SAEA-sequence-diagram.png` — interaction flow among the sampler, configuration set, optimization algorithm, surrogate model, and cloud evaluation stages
- `docs/thesis-diagrams.drawio` — editable source for the project diagrams used in the research/thesis materials

### How to use the documentation

- Start with `architecture_overview.md` to understand the algorithm and system decomposition
- Use `development_environment_setup.md` to prepare the environment
- Follow `running_optimization_processes.md` for the actual experiment workflow
- Inspect the UML diagrams when you need a visual view of the object relationships and execution flow
- Use the AWS and synthetic-dataset docs to interpret generated outputs and deployment artifacts

### Additional project references

The repository also contains operational artifacts in `data/`, `results/` and `logs/`, which complement the written documentation and are useful for reproducing and analyzing optimization runs.

## Quick start

For a standard local setup, follow the steps described in the docs:

1. Create and activate a Python 3.12 virtual environment
2. Install dependencies from `requirements.txt`
3. Generate an initial LHS sample for the target algorithm variant
4. Start the optimization with the chosen `main`, `model-only`, or `cloud-only` workflow
5. Evaluate the generated candidates on the real cloud infrastructure
6. Resume the run with the produced checkpoint and evaluation files until the budget is exhausted
