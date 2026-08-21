# Development Environment Setup

## Required Python version

**Python 3.12**

Check the installed version:

```bash
python3.12 --version
```

If Python 3.12 is not available, install it (Ubuntu/Debian):

```bash
sudo apt update
sudo apt install python3.12 python3.12-venv python3.12-dev
```

---

## Create the virtual environment

From the project root:

```bash
python3.12 -m venv .venv
```

Activate the virtual environment:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

To deactivate:

```bash
deactivate
```

---

## Install dependencies

With the venv active, upgrade `pip` and install the requirements:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Verify installation

```bash
python -c "import torch, diffusers, numpy; print('OK')"
```


# Running the Optimization Processes

This guide explains how to run the SAE-based optimization framework exposed by [src/sae/main.py](src/sae/main.py), including the main joint (model + cloud) optimization and the two decoupled baselines (model-only and cloud-only), together with their LHS sampling and resume commands.

## 1. Overview

`main.py` is a CLI entry point built with `argparse` and exposes two axes of choice:

1. **`algorithm`** — which optimization variant to run:
   - `main` — the joint SAE algorithm (`SaeAlgorithm`), optimizing model and cloud/infrastructure parameters together.
   - `model-only` — the decoupled model-only baseline (`ModelOnlySaeAlgorithm`).
   - `cloud-only` — the decoupled cloud-only baseline (`CloudOnlySaeAlgorithm`).
   - `lhs-sampler`, `model-only-lhs-sampler`, `cloud-only-lhs-sampler` — generate the initial Latin Hypercube Sampling (LHS) population for the corresponding algorithm above.
2. **`mode`** — for `main`, `model-only` and `cloud-only`, whether to `start` a fresh run or `resume` an interrupted one from a checkpoint.

The general invocation shape is:

```bash
python3 src/sae/main.py <algorithm> <mode> [options...]
```

## 2. Step 1 — Generate the initial LHS sample

Before starting any optimization run, an initial population must be sampled via Latin Hypercube Sampling. Each algorithm variant has its own sampler command, all sharing the same options:

| Option | Description | Default |
|---|---|---|
| `--provider` | Cloud provider, `AWS` or `AZURE` (required) | — |
| `--n-samples` | Number of feasible samples to keep | 45 |
| `--oversample` | Number of raw candidates generated before filtering to feasible ones | 103 |
| `--seed` | Random seed, for reproducibility | 46 |

### Joint (main) algorithm

```bash
python3 src/sae/main.py lhs-sampler --provider AWS --n-samples 76 --seed 550284
```

### Model-only baseline

```bash
python3 src/sae/main.py model-only-lhs-sampler --provider AWS --n-samples 20 --seed 49858
```

### Cloud-only baseline

```bash
python3 src/sae/main.py cloud-only-lhs-sampler --provider AWS --n-samples 50 --seed 50204
```

Each of these commands writes a CSV file of sampled configurations (e.g. `results/R2/lhs_samples.csv`, `results/B1/lhs_samples_mo.csv`, `results/B2/lhs_samples_bo.csv`) that is later passed as `--lhs-file` to the corresponding `start` command.

## 3. Step 2 — Start an optimization run

All three algorithms (`main`, `model-only`, `cloud-only`) share the same `start` options:

| Option | Description | Default |
|---|---|---|
| `--lhs-file` | Path to the CSV produced by the LHS sampler (required) | — |
| `--fe` | Number of function evaluations (fitness evaluations) budget (required) | — |
| `--provider` | Cloud provider, `AWS` or `AZURE` (required) | — |
| `--crossover-seed` | Seed for the crossover operator | 42 |
| `--mutation-seed` | Seed for the mutation operator | 99 |
| `--ranking-seed` | Seed for the ranking/selection step | 7 |
| `--parent-sampler-seed` | Seed for parent sampling | 123 |
| `--random-forest-state-seed` | Seed for the surrogate Random Forest model | 42 |
| `--p0` | Initial probability parameter | 0.45 |
| `--bar-A` | Accuracy constraint threshold | 0.37 |
| `--bar-C` | Budget constraint (cost) | 1.5 |
| `--bar-T` | Time limit constraint, in seconds | 3600.0 |

### Joint (main) algorithm

```bash
python3 src/sae/main.py main start --lhs-file results/R2/lhs_samples.csv --fe 95 --provider AWS \
    --crossover-seed 60417 \
    --mutation-seed 11558 \
    --ranking-seed 64717 \
    --parent-sampler-seed 9106 \
    --random-forest-state-seed 34915 \
    --p0 0.55 \
    --bar-A 0.319 \
    --bar-C 1.5 \
    --bar-T 2276
```

### Model-only baseline

```bash
python3 src/sae/main.py model-only start --lhs-file results/B1/lhs_samples_mo.csv --fe 95 --provider AWS \
    --crossover-seed 40054 \
    --mutation-seed 51794 \
    --ranking-seed 35839 \
    --parent-sampler-seed 16352 \
    --random-forest-state-seed 57967 \
    --p0 0.55 \
    --bar-A 0.319 \
    --bar-C 1.5 \
    --bar-T 2276
```

### Cloud-only baseline

```bash
python3 src/sae/main.py cloud-only start --lhs-file results/B2/lhs_samples_bo.csv --fe 95 --provider AWS \
    --crossover-seed 22196 \
    --mutation-seed 43762 \
    --ranking-seed 40867 \
    --parent-sampler-seed 45215 \
    --random-forest-state-seed 49883 \
    --p0 0.55 \
    --bar-A 0.319 \
    --bar-C 1.5 \
    --bar-T 2276
```

> **Note:** Since seeds are randomized per run, keep track of the seed values you use so that a run can be reproduced or repeated later.

## 4. Step 3 — Resume an interrupted run

Long-running optimizations require real (cloud) measurements between generations, so a run can be interrupted and later resumed from a checkpoint. The `resume` mode is available for `main`, `model-only` and `cloud-only`, and shares the same options:

| Option | Description |
|---|---|
| `--checkpoint` | Path to the `.pkl` checkpoint file saved by the previous run (required) |
| `--candidates` | Path to the CSV file with the real-world evaluation results for the pending candidates (required) |
| `--provider` | Cloud provider, `AWS` or `AZURE` (required) |

Checkpoints are stored under `logs/checkpoints/checkpoint_fe<FE>_gen<GEN>.pkl` (and may be moved to `results/<run>/checkpoints/`), and the candidates to evaluate under `logs/candidates/candidates_evaluated_<GEN>.csv` (and may be moved to `results/<run>/candidates/`).

### Joint (main) algorithm

```bash
python3 src/sae/main.py main resume --provider AWS \
    --checkpoint results/R2_95/checkpoints/checkpoint_fe94_gen56.pkl \
    --candidates results/R2_95/candidates/candidates_evaluated_56.csv
```

### Model-only baseline

```bash
python3 src/sae/main.py model-only resume --provider AWS \
    --checkpoint results/B1/checkpoints/checkpoint_fe29_gen25.pkl \
    --candidates results/B1/candidates/candidates_evaluated_25.csv
```

### Cloud-only baseline

```bash
python3 src/sae/main.py cloud-only resume --provider AWS \
    --checkpoint results/B2/checkpoints/checkpoint_fe32_gen5.pkl \
    --candidates results/B2/candidates/candidates_evaluated_5.csv
```

Resume/measure cycles are repeated (updating `--checkpoint` and `--candidates` to the latest generation files) until the function evaluation budget (`--fe`) set at `start` time is reached.

## 5. Typical end-to-end workflow

```mermaid
flowchart TD
    A["lhs-sampler / model-only-lhs-sampler / cloud-only-lhs-sampler"] --> B["main / model-only / cloud-only start"]
    B --> C["Evaluate generated candidates (real cloud measurements)"]
    C --> D["main / model-only / cloud-only resume"]
    D --> E{"FE budget reached?"}
    E -- No --> C
    E -- Yes --> F["Final Pareto front (e.g. logs/final_results/final_pareto_front.csv)"]
```

1. Run the appropriate `*-lhs-sampler` command to produce the initial population CSV.
2. Run `start` with that CSV to launch the optimization, which produces a checkpoint and a list of candidates to evaluate.
3. Evaluate the candidates (e.g. run the generated Infrastructure as a Code file(s) on the cloud provider).
4. Run `resume` pointing to the latest checkpoint and evaluated-candidates CSV.
5. Repeat steps 3–4 until the `--fe` budget is exhausted, then collect the final Pareto front.
