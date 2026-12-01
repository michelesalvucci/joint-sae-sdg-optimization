# SAE-based optimization of model and cloud parameters for Synthetic Dataset Generation

> [!IMPORTANT]
> **Preliminary version: the work behind this repository is currently under review for publication.**
> The complete, updated version of the repository will be released on a different GitHub account once the review is complete. It will include:
> - complete documentation
> - scripts for full reproducibility of the experiments
> - automation of the cloud measurements through `CloudRunner`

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
- `docs/development_environment_setup.md` — Python 3.12 setup, virtual environment creation, dependency installation, and verification steps; also covers the AWS deployment prerequisites (creating the out-of-band S3 results bucket with a globally unique name, and configuring `src/aws/constants.py` with the bucket/stack names, Docker image constants, and the `AZ_SUBNETS`/pricing constants needed when deploying to a region other than `eu-central-1`)
- `docs/running_optimization_processes.md` — how to generate LHS samples, launch new optimization runs, and resume interrupted runs for the joint and baseline algorithms
- `docs/synthetic_dataset_images.md` — explanation of the synthetic dataset pipeline, generated image artifacts, and their role in the optimization loop; also documents how to reproduce the thesis experiment images and how to register the published generator/evaluator image versions in `src/aws/constants.py` for automatic CloudFormation stack generation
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
3. Configure the local `.env` file and `PYTHONPATH` as described in [Running the optimization processes](docs/running_optimization_processes.md#environment-variables)
4. Generate an initial LHS sample for the target algorithm variant
5. Start the optimization with the chosen `main`, `model-only`, or `cloud-only` workflow
6. Evaluate the generated candidates on the real cloud infrastructure
7. Resume the run with the produced checkpoint and evaluation files until the budget is exhausted

### Environment variables

The root `.env` file is local and git-ignored. In VS Code, configure the Python extension to load it with `"python.envFile": "${workspaceFolder}/.env"` and `"python.terminal.useEnvFile": true`. When running from a terminal, set the same variables in that terminal before launching the program; see the [full instructions](docs/running_optimization_processes.md#environment-variables).

> **Note on reproducibility:** the reported thesis results and the outputs (`docs/aws_sdg_outputs.md`) were produced on **Ubuntu 24.04.1 LTS** with an **Intel(R) Xeon(R) Platinum 8259CL CPU @ 2.50GHz**. Even with identical seeds, data, and scikit-learn version, the cost prediction of the regressor can differ slightly across CPU/OS combinations. These small differences can change the optimization trajectory, therefore bit-for-bit reproduction requires the same OS and CPU; see [Platform-dependent surrogate predictions](/docs/aws_sdg_outputs.md#6-platform-dependent-surrogate-predictions).

## Third-party data
Third-party datasets are not distributed with this repository or through a public container registry. The repository provides scripts that allow users to download the required data from their original sources and prepare them locally for inclusion in the experimental Docker images.

### COCO
The experiments use selected images and annotations from the COCO 2017 dataset. These data are downloaded from the official source through `data/COCO_downloader.py` and are not committed to the repository.

See the [synthetic dataset documentation](/docs/synthetic_dataset_images.md) for reproducibility details on downloading the images used in the thesis experiments.

COCO annotations are licensed under Creative Commons Attribution 4.0. Copyright in the original images remains with the respective Flickr contributors. Users downloading and using the dataset are responsible for complying with the applicable COCO Terms of Use and image licences.

The repository's MIT License does not apply to the downloaded COCO images or annotations.

## References
COCO (n.d.). Terms of Use. https://cocodataset.org/#termsofuse

Hugging Face - EulerDiscreteScheduler (30.05.2026). https://huggingface.co/docs/diffusers/api/schedulers/euler

Hugging Face - stable-diffusion-v1-5 (20.04.2026). https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5

Ultralytics Documentation (11.04.2026). https://docs.ultralytics.com/models/yolov8/#performance-metrics

Gu, Q., Wang, Q., Xiong, N. N., Jiang, S., & Chen, L. (2022). Surrogate-assisted evolutionary algorithm for expensive constrained multi-objective discrete optimization problems. _Complex & In-telligent Systems, 8_(4), 2699–2718. https://doi.org/10.1007/s40747-020-00249-x

Hanawa, Y., Harada, T., & Miura, Y. (2025). Impact of surrogate model accuracy on performance and model management strategy in surrogate-assisted evolutionary algorithms. _Array, 27_, 100461. https://doi.org/10.1016/j.array.2025.100461

Liu, L., Ouyang, W., Wang, X., Fieguth, P., Chen, J., Liu, X., & Pietikäinen, M. (2019). Deep Learning for Generic Object Detection: A Survey. _Int J Comput Vis 128_, 261–318. https://doi.org/10.1007/s11263-019-01247-4

Lu, C., Zhou, Y., Bao, F., Chen, J., Li, C., & Zhu, J. (2022). DPM-solver: a fast ODE solver for diffusion probabilistic model sampling in around 10 steps. In _Proceedings of the 36th International Conference on Neural Information Processing Systems (NIPS '22)_. Curran Associates Inc., Red Hook, NY, USA, Article 418, 5775–5787. https://dl.acm.org/doi/10.5555/3600270.3600688. [Online]. Available: arXiv:2206.00927.

MLCommons (2024, August 28). SDXL: An MLPerf Inference benchmark for text-to-image generation. https://mlcommons.org/2024/08/sdxl-mlperf-text-to-image-generation-benchmark/

Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You Only Look Once: Unified, Real-Time Object Detection. _2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)_, Las Vegas, NV, USA, 2016, pp. 779-788. https://doi.org/10.1109/CVPR.2016.91

Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022). High-Resolution Image Synthesis with Latent Diffusion Models. _2022 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)_, 10674–10685. https://doi.org/10.1109/CVPR52688.2022.01042

Zhao, W., Bai, L., Rao, Y., Zhou, J., & Lu, J. (2023). UniPC: A Unified Predictor-Corrector Framework for Fast Sampling of Diffusion Models. In _Proceedings of the 37th International Conference on Neural Information Processing Systems (NIPS '23)_. Curran Associates Inc., Red Hook, NY, USA, Article 2170, 49842–49869. https://dl.acm.org/doi/10.5555/3666122.3668292. [Online]. Available: arXiv: 2302.04867.

Zitzler, E., Thiele, L., Laumanns, M., Fonseca, C. M., & Da Fonseca, V. G. (2003). Performance assessment of multiobjective optimizers: An analysis and review. _IEEE Transactions on Evolutionary Computation, 7_(2), 117–132. https://doi.org/10.1109/TEVC.2003.810758
