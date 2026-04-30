# Joint SAE-based optimization of model and cloud parameters for Diffusion-based Synthetic Dataset Generation

`joint-sae-sdg-optimization`

A framework for optimizing diffusion-based synthetic datasets generation pipeline configurations using surrogate-assisted evolutionary search, with support for cloud infrastructure deployment and benchmarks.

## Modules

### `src/sae/` — Surrogate-Assisted Evolutionary Algorithm
The core optimization algorithm. Iteratively samples configurations, evaluates them on the target pipeline, and trains surrogate models to guide the search toward high-performing regions of the configuration space.

- **`baselines/`** — Alternative search strategies used for comparison (e.g., cloud-only, model-only).
- **`ablation_studies/`** — Variants of the algorithm with individual components disabled or replaced (e.g., linear surrogate model) to quantify each component's contribution.

#### Sample commands
Start main SAE algorithm — use run.py at the project root for CLI invocation.

To generate the initial LHS-sampled population:
```
python3 src/sae/main.py lhs-sampler --provider AWS --n-samples 45 --seed 46
```

To start optimization execution:
```
python3 src/sae/main.py main start --lhs-file data/lhs_samples.csv --fe 95 --provider AWS \
    --crossover-seed 42 \
    --mutation-seed 99 \
    --ranking-seed 7 \
    --parent-sampler-seed 123 \
    --random-forest-state-seed 42
```

To resume the optimization execution after real measuraments:
```
python3 src/sae/main.py main resume --provider AWS --checkpoint logs/checkpoints/checkpoint_fe73_gen3.pkl \
                        --candidates data/candidates_evaluated_3.csv
```

Same examples with baseliens and ablation studies:
```
python3 src/sae/main.py model-only-lhs-sampler --provider AWS --n-samples 20 --seed 46

python3 src/sae/main.py model-only start --lhs-file data/lhs_samples.csv --fe 45 --provider AWS \
    --crossover-seed 42 \
    --mutation-seed 99 \
    --ranking-seed 7 \
    --parent-sampler-seed 123 \
    --random-forest-state-seed 42 \
    --p0 0
```    

```
python3 src/sae/main.py model-only resume --provider AWS --checkpoint logs/checkpoints/checkpoint_fe10_gen2.pkl \
                                --candidates data/candidates_evaluated.csv
```

```
python3 src/sae/main.py ablation-a1 start --lhs-file data/lhs_samples.csv --fe 95 --provider AWS
```

```
python3 src/sae/main.py ablation-a1 resume --provider AWS --checkpoint logs/checkpoints/checkpoint_fe10_gen2.pkl \
                                --candidates data/candidates_evaluated.csv
```

### `src/aws/` — AWS Infrastructure
Generates and manages the AWS infrastructure code required to run the optimization pipeline on the cloud. Includes an AWS Step Functions state machine, Lambda handlers for orchestration, and utilities for cost accounting and scaling.

### `src/azure/` — Azure Infrastructure
Generates the Azure infrastructure code for deploying the optimization pipeline on Azure.

### `src/analysis/` — Preliminary Analysis
Tools for understanding the configuration space prior to or after optimization, including permutation importance and fitness landscape analysis.

### `src/synthetic_dataset/` — Benchmarks
Self-contained benchmarks used to evaluate the optimization pipeline. Each benchmark consists of:
- **`generator/`** — Generates synthetic datasets according to a parametric specification; packaged as a Docker container deployed in the cloud pipeline.
- **`evaluator/`** — Evaluates the quality of a trained model on the generated dataset (e.g., YOLO mAP); also packaged as a Docker container for cloud deployment.
