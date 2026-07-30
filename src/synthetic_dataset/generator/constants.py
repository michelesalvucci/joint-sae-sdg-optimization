import os
from pathlib import Path

PROMPT_BY_CATEGORY = {
    "airplane": "an airplane, professional aviation photography, high resolution",
    #"stop_sign": "a stop sign, professional street photography, high resolution",
    "bus": "a bus, professional transportation photography, high resolution",
    #"elephant": "an elephant, professional wildlife photography, high resolution",
    "horse": "a horse, professional photography, high resolution",
}

# ── storage backend ──────────────────────────────────────────────────────────
STORAGE_TYPE = os.getenv("STORAGE_TYPE", "EBS")
DATA_BUCKET_NAME = os.getenv("DATA_BUCKET_NAME", "")
DATA_BUCKET_STORAGE_CLASS = os.getenv("DATA_BUCKET_STORAGE_CLASS", "STANDARD")
DATA_MOUNT_PATH = os.getenv("DATA_MOUNT_PATH", Path(__file__).resolve().parent / "output")
GENERATOR_INPUT_DIR = Path("/app/input")

GUIDANCE_SCALE = 7.5
CONTROLNET_CONDITIONING_SCALE = 1.0

# Generator inputs are always read from the local directory embedded in the
# container image. Output continues to use the configured storage backend.
# Layout: {GENERATOR_INPUT_DIR}/{category}/images/*.jpg  and  …/labels/*.txt
OUTPUT_DIR = DATA_MOUNT_PATH
