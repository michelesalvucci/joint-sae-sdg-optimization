

# surrogate/mock oracle
import math
from pathlib import Path
import statistics
import numpy as np
from entity.configuration_set import ConfigurationSet


"""
Prezzi calcolati su N. Virginia
"""


# ====================================================================== #
#  Cloud cost model constants                                             #
# ====================================================================== #

# On-demand hourly rates (USD/hr) for common ML GPU instances
_INSTANCE_HOURLY_RATE: dict[str, float] = {
    # T4 (G4dn)
    "g4dn.xlarge":    0.658,    # 1× NVIDIA T4,    4 vCPU,  16 GB
    "g4dn.2xlarge":   0.940,    # 1× NVIDIA T4,    8 vCPU,  32 GB
    "g4dn.4xlarge":   1.505,    # 1× NVIDIA T4,   16 vCPU,  64 GB
    "g4dn.8xlarge":   2.720,    # 1× NVIDIA T4,   32 vCPU, 128 GB
    # A10G (g5)
    "g5.xlarge":      1.258,    # 1× NVIDIA A10G,  4 vCPU,  16 GB
    "g5.2xlarge":     1.516,    # 1× NVIDIA A10G,  8 vCPU,  32 GB
    "g5.4xlarge":     2.031,    # 1× NVIDIA A10G, 16 vCPU,  64 GB
    "g5.8xlarge":     3.061,    # 1× NVIDIA A10G, 32 vCPU, 128 GB
    # L4 Tensor Core (g6)
    "g6.xlarge":      1.006,    # 1× NVIDIA L4,    4 vCPU,  16 GB
    "g6.2xlarge":     1.222,    # 1× NVIDIA L4,    8 vCPU,  32 GB
    "g6.4xlarge":     1.655,    # 1× NVIDIA L4,   16 vCPU,  64 GB
    "g6.8xlarge":     2.519,    # 1× NVIDIA L4,   32 vCPU, 128 GB
    # L40S Tensor Core (g6e)
    "g6e.xlarge":     2.327,    # 1× NVIDIA L40S,  4 vCPU,  16 GB
    "g6e.2xlarge":    2.804,    # 1× NVIDIA L40S,  8 vCPU,  32 GB
    "g6e.4xlarge":    3.757,    # 1× NVIDIA L40S, 16 vCPU,  64 GB
    "g6e.8xlarge":    5.663,    # 1× NVIDIA L40S, 32 vCPU, 128 GB
}

# Speed-up factor relative to g4dn.xlarge baseline
_INSTANCE_SPEED: dict[str, float] = {
    # T4 (G4dn)
    "g4dn.xlarge":   1.00,
    "g4dn.2xlarge":  1.10,
    "g4dn.4xlarge":  1.35,
    "g4dn.8xlarge":  1.50,
    # A10G (g5)
    "g5.xlarge":     2.10,
    "g5.2xlarge":    2.20,
    "g5.4xlarge":    2.35,
    "g5.8xlarge":    2.50,
    # L4 Tensor Core (g6)
    "g6.xlarge":     1.80,
    "g6.2xlarge":    1.90,
    "g6.4xlarge":    2.05,
    "g6.8xlarge":    2.20,
    # L40S Tensor Core (g6e)
    "g6e.xlarge":    3.20,
    "g6e.2xlarge":   3.35,
    "g6e.4xlarge":   3.55,
    "g6e.8xlarge":   3.80,
}

# Compute-unit (GPU replica) speed-up — diminishing returns from communication overhead
_COMPUTE_SPEED: dict[int, float] = {1: 1.0, 2: 1.85, 4: 3.40, 8: 6.00}

# Storage I/O latency added to wall-clock runtime (seconds)
# Key: (storage_type_prefix, storage_performance_str)  — prefix is "S3", "EBS", or "EFS"
_STORAGE_IO_OVERHEAD: dict[tuple[str, str], float] = {
    ("S3",  "Standard"):    3.5,   # object-store latency
    ("EBS", "Standard"):    0.8,   # gp3 balanced SSD
    ("EBS", "Performance"): 0.2,   # io2 provisioned IOPS
    ("EFS", "Standard"):    1.5,   # EFS bursting — higher latency than EBS
}

# Base storage cost per run (USD), normalised to 512 px reference resolution.
# Reflects per-batch I/O cost for a typical 100-image dataset (~25 MB at 512 px).
_STORAGE_COST_BASE: dict[tuple[str, str], float] = {
    ("S3",  "Standard"):    0.00006,   # $0.023 /GB/month
    ("EBS", "Standard"):    0.00011,   # gp3 ~$0.08 /GB/month
    ("EBS", "Performance"): 0.00035,   # io2 ~$0.125/GB/month + IOPS charge
    ("EFS", "Standard"):    0.00020,   # EFS ~$0.30/GB/month (bursting)
}

# Storage throughput (MB/s) — sequential read bandwidth for data loading.
# Drives I/O bottleneck: when GPU data appetite exceeds storage bandwidth,
# the GPU idles waiting for data (data starvation).
_STORAGE_THROUGHPUT: dict[tuple[str, str], float] = {
    ("S3",  "Standard"):    100.0,   # single-stream S3 GET throughput
    ("EBS", "Standard"):    250.0,   # gp3 baseline throughput
    ("EBS", "Performance"): 1000.0,  # io2 provisioned IOPS / throughput
    ("EFS", "Standard"):    150.0,   # EFS bursting throughput
}

# Per-GPU data processing appetite (MB/s at 512 px baseline).
# Represents how fast each GPU type consumes training data during
# forward/backward passes; faster GPUs starve more easily on slow storage.
_INSTANCE_DATA_APPETITE: dict[str, float] = {
    # T4 (G4dn)
    "g4dn.xlarge":   120.0,
    "g4dn.2xlarge":  125.0,
    "g4dn.4xlarge":  130.0,
    "g4dn.8xlarge":  135.0,
    # A10G (g5)
    "g5.xlarge":     200.0,
    "g5.2xlarge":    210.0,
    "g5.4xlarge":    220.0,
    "g5.8xlarge":    230.0,
    # L4 Tensor Core (g6)
    "g6.xlarge":     180.0,
    "g6.2xlarge":    190.0,
    "g6.4xlarge":    200.0,
    "g6.8xlarge":    210.0,
    # L40S Tensor Core (g6e)
    "g6e.xlarge":    300.0,
    "g6e.2xlarge":   315.0,
    "g6e.4xlarge":   330.0,
    "g6e.8xlarge":   345.0,
}

# YOLO checkpoint size at 640 px reference resolution (MB).
_YOLO_CHECKPOINT_SIZE_MB: float = 150.0
# Number of checkpoints saved during 50-epoch training.
_YOLO_NUM_CHECKPOINTS: int = 5


def _get_storage_key(storage_type: str, storage_perf: str) -> tuple[str, str]:
    # ConfigurationSet returns full strings like "S3 Standard", "EBS gp3", "EFS bursting";
    # extract the technology prefix for lookup.
    prefix = storage_type.split()[0]  # "S3", "EBS", or "EFS"
    storage_key = (prefix, storage_perf)
    if storage_key not in _STORAGE_IO_OVERHEAD:
        raise ValueError(
            f"Unsupported storage profile: {storage_type}/{storage_perf}."
        )
    return storage_key


# ====================================================================== #
#  Cost helper (also used by the GA surrogate evaluation)                 #
# ====================================================================== #

def compute_cost(cfg: ConfigurationSet, runtime_seconds: float) -> float:
    """
    Deterministically estimate the cloud cost (USD) for a single pipeline run
    given the ConfigurationSet and the actual (or predicted) wall-clock runtime.

    Cost = compute_cost + storage_cost
        compute_cost = hourly_rate * compute_units * runtime / 3600
        storage_cost = base_rate[storage_type][storage_perf] * (res / 512)^2
    
    Note: compute_multiplier applies only to the generation phase (~3/4 of runtime),
    and is divided for multi-GPU instances since compute units execute there.
    """
    instance_type    = cfg.get_instance_type()
    storage_type     = cfg.get_storage_type()
    storage_perf     = cfg.get_storage_performance()
    res              = cfg.get_resolution()
    n_images         = cfg.get_num_generated_images()
    compute_units    = cfg.get_compute_units()

    # Map instance types to number of GPUs
    instance_gpu_count = {
        "g4dn.xlarge":   1, "g4dn.2xlarge":  1, "g4dn.4xlarge":  1, "g4dn.8xlarge":  1,
        "g5.xlarge":     1, "g5.2xlarge":    1, "g5.4xlarge":    1, "g5.8xlarge":    1,
        "g6.xlarge":     1, "g6.2xlarge":    1, "g6.4xlarge":    1, "g6.8xlarge":    1,
        "g6e.xlarge":    1, "g6e.2xlarge":   1, "g6e.4xlarge":   1, "g6e.8xlarge":   1,
    }
    num_gpus = instance_gpu_count.get(instance_type, 1)
    
    hourly_rate   = _INSTANCE_HOURLY_RATE[instance_type]
    
    # Generation phase: ~3/4 of runtime, compute_units multiplier applies
    gen_runtime = runtime_seconds * 0.75
    gen_compute_units = compute_units / num_gpus
    gen_compute_cost = hourly_rate * gen_compute_units * gen_runtime / 3600.0
    
    # Training phase: ~1/4 of runtime, no compute multiplier (single-GPU training)
    train_runtime = runtime_seconds * 0.25
    train_compute_cost = hourly_rate * train_runtime / 3600.0
    
    compute_cost_ = gen_compute_cost + train_compute_cost

    storage_key   = _get_storage_key(storage_type, storage_perf)
    # Scale with (resolution^2) and with the generated dataset size N.
    storage_cost_ = (
        _STORAGE_COST_BASE[storage_key]
        * (res / 512.0) ** 2
        * (n_images / 100.0)
    )

    return compute_cost_ + storage_cost_


# ====================================================================== #
#  Mock oracle                                                             #
# ====================================================================== #
# Repeat each expensive real evaluation multiple times (different seeds)
# to reduce stochasticity and stabilise ranking (Kendall τ).
# IMPORTANT: each repeat counts toward the exact-evaluation budget (fe).
REAL_RUN_SEEDS: tuple[int, ...] = (11, 22, 33, 249, 29481)

def real_run_median(
    config: ConfigurationSet,
    *,
    fe_start: int,
) -> tuple[float, float, float, int, float, bool, float]:
    """Run the real oracle multiple times and aggregate with the median.

    Returns (acc_med, runtime_med, cost_med, fe_end, cost_total, is_infeasible, acc_std).
    - fe_end counts ALL repeats (budget accounting)
    - cost_total is the sum of costs of all repeats (spent budget)
    - acc_std is the measured standard deviation of accuracy across seeds,
      reflecting real run-to-run noise for this configuration
    """
    accs: list[float] = []
    runs: list[float] = []
    costs: list[float] = []
    fe = fe_start

    for seed in REAL_RUN_SEEDS:
        acc, runtime, cost = __real_run(config, seed=seed)
        if acc is None:
            costs.append(cost)
            return (
                None,
                None,
                None,
                fe + 1,  # count this run's fe
                float(sum(costs)),
                True,
                0.0,
            )
        accs.append(acc)
        runs.append(runtime)
        costs.append(cost)

        fe += 1
        # Log each replicate as a separate exact evaluation.
        #log_fn(fe, Individual(config=config, accuracy=acc, runtime=runtime, cost=cost))

    return (
        float(statistics.median(accs)),
        float(statistics.median(runs)),
        float(statistics.median(costs)),
        fe,
        float(sum(costs)),
        False,
        float(np.std(accs)),
    )


def __real_run(
    configurationSet: ConfigurationSet,
    *,
    seed: int | None = None,
) -> tuple[float, float, float]:
    """
    Surrogate / mock oracle for the full SD+ControlNet → YOLOv7 pipeline.

    Pipeline
    --------
    1. For each bounding-box region in the source dataset, StableDiffusion v1.5 with
       a ControlNet (Canny edge detector) replaces the crop with a prompt-guided
       synthetic object.  This produces N = num_generated_images labelled training
       samples (image + bounding-box annotation).
    2. YOLOv7 is fine-tuned for YOLO_EPOCHS epochs on those N synthetic images.
    3. The model is evaluated on a fixed held-out real validation set; the result
       is the real mean Average Precision (mAP@0.5:0.95).

    Accuracy (mAP)
    --------------
    mAP is the product of two independent factors:
      • image_quality  — per-image quality of the SD+ControlNet output, driven by
                         the diffusion hyperparameters (same physics as before):
                           step_factor : log saturation over inference steps
                           gs_factor   : Gaussian bell around guidance_scale = 7.5
                           res_factor  : sub-linear gain from higher resolution
                           sched_factor: scheduler quality multiplier
                           ccs_factor  : inverted-U at ccs = 0.75
      • n_factor       — dataset-size benefit; log-saturating over N ∈ [50…1000]:
                           n_factor = log(N+1) / log(1001)
                           N=50  → 0.59 | N=100 → 0.69 | N=500 → 0.90 | N=1000 → 1.0

    mAP = YOLO_MAP_CEILING × image_quality × n_factor   (+ Gaussian noise)
    YOLO_MAP_CEILING = 0.75 — empirical ceiling for YOLOv7 trained on SD-synthetic data.

    Runtime (seconds)
    -----------------
    Two sequential phases:

    Phase 1 — SD+ControlNet generation (N images):
      per_image_gen = steps × base_time_per_step × scheduler_overhead
      gen_runtime   = N × per_image_gen
      Calibration: steps=25, res=512, Euler, T4 → ~0.6 s/step → 15 s/image

    Phase 2 — YOLOv7 training (YOLO_EPOCHS epochs on N images):
      train_runtime = N × base_yolo_time_per_image × YOLO_EPOCHS
      base_yolo_time_per_image = 0.024 × (res/640)²   [s per image per epoch on T4]
      Calibration: N=100, res=640, T4 → 0.024 × 100 × 50 ≈ 120 s

    Both phases share the same cloud speed-up factors:
      instance_type, compute_units overhead.
    Storage I/O is charged once (Phase 1 dataset loading + Phase 2 checkpoint I/O).

    Cost model
    ----------
    cost = (hourly_rate × total_runtime) / 3600
         + storage_cost_base × (res / 512)²   [normalised per-run I/O cost]
    """
    steps    = configurationSet.get_num_inference_steps()
    gs       = 7.5   # fixed: not a search parameter; optimal guidance scale for SD v1.5
    res      = configurationSet.get_resolution()
    sched    = configurationSet.get_scheduler()           # "Euler", "DDIM", "DPM", "UNIPC"
    ccs      = 0.75  # fixed: not a search parameter; optimal ControlNet conditioning scale
    n_images = configurationSet.get_num_generated_images()  # N synthetic training images
    # Cloud params
    instance_type    = configurationSet.get_instance_type()
    compute_units    = configurationSet.get_compute_units()
    storage_type     = configurationSet.get_storage_type()
    storage_perf     = configurationSet.get_storage_performance()

    # When a seed is provided, make the run reproducible. This enables
    # repeated evaluations (e.g., 3 seeds) and common-random-numbers
    # comparisons across candidates.
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ #
    #  DIFFUSION IMAGE-QUALITY FACTORS (per generated image)              #
    # ------------------------------------------------------------------ #

    def _sigmoid(x: float) -> float:
        # numerically stable enough for the small x-range we use here
        return 1.0 / (1.0 + math.exp(-x))

    # Steps: log growth — most gain between 4→25, diminishing returns up to 100
    # Range: 4→0.10, 10→0.15, 25→0.24, 50→0.29, 100→0.34
    step_factor = math.log(steps + 1) / math.log(101)
    step_factor *= 0.34 

    #print("step factor", step_factor)

    # Guidance scale: bell curve, optimal at 7.5, sigma=3.5
    # gs=1.0 → ~0.18 | gs=7.5 → 1.0 | gs=15.0 → ~0.10
    gs_factor = math.exp(-((gs - 7.5) ** 2) / (2 * 3.5 ** 2))

    # Resolution: sub-linear — YOLOv7 benefits from sharper bounding-box crops
    # log(res - 64) / log(640): 256→0.77, 512→0.92, 768→1.0
    res_factor = math.log(res - 64) / math.log(640)
    res_factor *= 0.34

    #print("res factor", res_factor)

    # Scheduler: quality depends on the regime (steps/resolution).
    # Higher-order solvers tend to help at low step counts, while Euler
    # catches up when steps are high.
    if sched == "Euler":
        sched_factor = 0.06 + 0.06 * _sigmoid((steps - 20) / 5.0)
    elif sched == "DDIM":
        sched_factor = 0.12 + 0.03 * _sigmoid((steps - 15) / 4.0)
    elif sched == "DPM":
        sched_factor = 0.32 + 0.05 * _sigmoid((15 - steps) / 4.0) + 0.02 * _sigmoid((res - 512) / 96.0)
    elif sched == "UNIPC":
        sched_factor = 0.34 + 0.04 * _sigmoid((16 - steps) / 5.0)

    #print("sched factor", sched_factor)

    # ControlNet conditioning scale: inverted-U peaking at 0.75
    # Too low → edge structure ignored (blurry objects); too high → hallucinated edges.
    # ccs=0.50 → 0.844 | ccs=0.75 → 1.0 | ccs=1.0 → 0.844
    ccs_factor = 1.0 - 2.5 * (ccs - 0.75) ** 2
    ccs_factor *= 0.34

    #print("ccs factor", ccs_factor)

    # Interaction: high resolution with too few steps tends to under-sample
    # structure, causing blur/edge mismatch.
    undersampling_penalty = 1.0 - 0.22 * _sigmoid((res - 512) / 96.0) * _sigmoid((25 - steps) / 6.0)

    #print("undersampling penalty", undersampling_penalty)

    # Composite per-image quality score (kept in [0, 1])
    image_quality = (
        0.27 * step_factor  +
        0.02 * gs_factor    +
        0.28 * res_factor   +
        0.31 * sched_factor +
        0.12 * ccs_factor
    ) * undersampling_penalty

    image_quality = float(np.clip(image_quality, 0.0, 1.0))

    # ------------------------------------------------------------------ #
    #  YOLO7 mAP (real accuracy metric)                                   #
    # ------------------------------------------------------------------ #
    # Dataset-size benefit: log-saturating gain from more synthetic images.
    # Realistic twist: when image_quality is not high, pushing N very large can
    # start to hurt due to domain-noise accumulation and synthetic bias.
    base_n = math.log(n_images + 1) / math.log(1001)

    overuse = max(0.0, (n_images - 500) / 500.0)  # 0 until N>500
    # Many low-quality synthetic images can degrade downstream training.
    domain_gap_penalty = 0.15 * (overuse ** 1.5) * (1.0 - image_quality)
    # Even with good quality, very large synthetic sets have diminishing returns.
    duplication_penalty = 0.03 * (overuse ** 2.0)
    n_factor = base_n * (1.0 - domain_gap_penalty - duplication_penalty)
    n_factor = float(np.clip(n_factor, 0.0, 1.0))

    # Empirical mAP ceiling for YOLOv7 fine-tuned on SD-synthetic annotations.
    # Even with perfect image quality and infinite data, domain-gap between
    # synthetic and real-world objects caps performance at ~0.75 mAP@0.5:0.95.
    YOLO_MAP_CEILING = 0.75

    accuracy = YOLO_MAP_CEILING * image_quality * n_factor

    # Gaussian noise — reflects across-run variance in image batch diversity
    # and stochastic YOLOv7 initialisation.
    # Heteroscedastic noise: larger N stabilises training, but poor image
    # quality increases variance.
    noise_std = (0.014 * math.sqrt(50.0 / max(50, n_images))) * (1.0 + 0.8 * (1.0 - image_quality))
    accuracy += float(rng.normal(0.0, noise_std))
    accuracy  = float(np.clip(accuracy, 0.0, 1.0))

    # ------------------------------------------------------------------ #
    #  RUNTIME (seconds) — two-phase pipeline                             #
    # ------------------------------------------------------------------ #

    # Per-step wall-clock overhead relative to Euler baseline
    scheduler_time_overhead = {
        "Euler": 1.00,   # baseline
        "DDIM":  1.00,   # same UNet calls as Euler
        "DPM":   1.15,   # DPMSolverMultistep: extra function evaluations per step
        "UNIPC": 1.10,   # unified predictor-corrector: mild overhead
    }
    time_overhead = scheduler_time_overhead[sched]

    # --- Phase 1: SD+ControlNet image generation --------------------------
    # Calibration: 1 image, steps=25, res=512, Euler on T4 ≈ 15 s
    #   base_time_per_step = 0.6 × (res/512)²   [seconds/step, quadratic in resolution]
    base_time_per_step = 0.6 * (res / 512) ** 2          # s / step / image

    # Regime change: at high resolution / high steps, memory pressure can force
    # lower batch sizes and extra overhead (more pronounced on weaker GPUs).
    vram_pressure = _sigmoid((res - 512) / 96.0) * _sigmoid((steps - 25) / 10.0)
    vram_mult_by_instance = {
        "g4dn.xlarge":   1.22,   # T4 16 GB — moderate VRAM pressure at high res
        "g4dn.4xlarge":  1.18,   # T4 16 GB + wider bus
        "g5.xlarge":     1.10,   # A10G 24 GB — ample VRAM
        "g4dn.12xlarge": 1.12,   # 4× T4 16 GB each — tasks distributed, mild pressure
    }
    vram_overhead_mult = 1.0 + (vram_mult_by_instance.get(instance_type, 1.12) - 1.0) * vram_pressure

    per_image_gen_time = steps * base_time_per_step * time_overhead * vram_overhead_mult
    gen_runtime = n_images * per_image_gen_time           # all N images, sequential

    # Cloud speed-ups (generation phase)
    gen_runtime /= _INSTANCE_SPEED[instance_type]
    compute_speed = _COMPUTE_SPEED.get(compute_units, 1.0)
    gen_runtime /= compute_speed

    # Storage I/O: dataset loading (source images) + writing N generated images
    storage_key = _get_storage_key(storage_type, storage_perf)
    base_storage_overhead = _STORAGE_IO_OVERHEAD[storage_key]
    storage_bw = _STORAGE_THROUGHPUT[storage_key]

    # I/O bottleneck (data starvation): when GPU processes data faster than
    # storage can deliver, the GPU idles between batches.  The starvation
    # factor is the ratio of aggregate GPU data appetite to storage bandwidth.
    # With multiple compute units each GPU reads in parallel, saturating the
    # storage link earlier.
    gpu_demand_mbps = (
        _INSTANCE_DATA_APPETITE[instance_type]
        * compute_units
        * (res / 512.0) ** 2
    )
    io_starvation = max(1.0, gpu_demand_mbps / storage_bw)

    gen_runtime *= io_starvation
    gen_runtime += base_storage_overhead

    # --- Phase 2: YOLOv7 training -----------------------------------------
    # Calibration: N=100 images, res=640 px, T4 → ~0.024 s/image/epoch × 50 epochs ≈ 120 s
    YOLO_EPOCHS = 100
    base_yolo_time_per_image = 0.024 * (res / 640) ** 2  # s / image / epoch on T4 # TODO: questo lo posso misurare
    # Training efficiency: for larger N and higher resolution, multi-GPU scaling
    # becomes less efficient due to I/O + synchronisation overhead.
    scale_penalty = 1.0 - 0.10 * _sigmoid((n_images - 200) / 120.0) * _sigmoid((res - 512) / 96.0)
    effective_compute_speed = max(1.0, compute_speed * scale_penalty)

    train_runtime = n_images * base_yolo_time_per_image * YOLO_EPOCHS

    # Cloud speed-ups (training phase — same instance, same parallelism)
    train_runtime /= _INSTANCE_SPEED[instance_type]
    train_runtime /= effective_compute_speed

    # I/O bottleneck on training data loading (same starvation model as Phase 1)
    train_runtime *= io_starvation

    # Storage I/O: loading generated dataset + writing model checkpoint
    train_runtime += base_storage_overhead

    # Checkpoint I/O: YOLOv7 saves intermediate checkpoints during training.
    # Larger models (higher resolution) produce bigger checkpoints; slow storage
    # makes each save more expensive.
    checkpoint_size_mb = _YOLO_CHECKPOINT_SIZE_MB * (res / 640.0) ** 2
    checkpoint_io_time = _YOLO_NUM_CHECKPOINTS * checkpoint_size_mb / storage_bw
    train_runtime += checkpoint_io_time

    # --- Total runtime ----------------------------------------------------
    runtime = gen_runtime + train_runtime

    # Relative Gaussian noise
    interruption_penalty = 0.0

    cost = compute_cost(configurationSet, runtime)

    # Not billed runtime
    runtime += 120 * interruption_penalty  # each interruption adds 2 minutes to runtime
    runtime  = float(max(0.5, runtime))

    runtime += 60 # Fixed warm-up of the pipeline
    runtime += 240 # Fixed Download SD Model and run-up of the task
    runtime += 180 # Fixed download Evaluator Model and run-up of the task

    return accuracy, runtime, cost


