from pathlib import Path

# Directories
CHECKPOINT_DIR = Path(__file__).resolve().parent.parent.parent / "logs" / "checkpoints"
CANDIDATES_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "logs" / "candidates"
PLOT_DIR = Path(__file__).resolve().parent.parent.parent / "logs" / "sae_plots"
LOGS_DIR = Path(__file__).resolve().parent.parent.parent / "logs" / "sae_logs"
PARETO_FRONT_DIR = Path(__file__).resolve().parent.parent.parent / "logs" / "pareto_front.csv"
CLOUD_PROVIDER_OUTPUT_ABSOLUTE_DIR = Path(__file__).resolve().parent.parent.parent / "logs" / "configurations"
LHS_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"

# SAEA parameters
MAX_CONSECUTIVE_NO_CANDIDATES = 100
RMSE_REDUCTION = 0.15
OFFLINE_EXECUTION = False
# Cross probability
P_C = 1  # Gu et al. 2022, p. 2706 NP
# Mutation probability
P_M = 0.4  # Gu et al. 2022, p. 2706 NP

# Benchmark parameters
GENERATOR_SEED = 157
EVALUATOR_SEED = 42
CLASSES=["airplane", "elephant", "bus"]

# Default values for decoupled strategies
PRACTITIONER_DEFAULTS_MODEL = {
    "num_inference_steps": 25,
    "resolution": 512,
    "scheduler": 0,
    "num_generated_images": 100,
}

PRACTITIONER_DEFAULTS_CLOUD = {
    "AWS": {
        "generator_vcpus": 16,
        "generator_gpu_type": 1,
        "evaluator_vcpus": 32,
        "evaluator_gpu_type": 0,
        "compute_units": 2,
        "storage_type": 3,  
    },
    "AZURE": {
        "generator_vcpus": 4,
        "generator_gpu_type": 0,  
        "evaluator_vcpus": 4,
        "evaluator_gpu_type": 0,  
        "compute_units": 1,
        "storage_type": 0,  
    }
}
