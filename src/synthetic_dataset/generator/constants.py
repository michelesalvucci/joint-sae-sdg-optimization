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
# STORAGE_TYPE     : "S3" | "EBS" | "EFS" (default: "EBS")
# DATA_BUCKET_NAME : S3 bucket name            (used when STORAGE_TYPE=S3)
# DATA_BUCKET_STORAGE_CLASS : S3 storage class applied on writes
# DATA_MOUNT_PATH  : EBS/EFS mount root (used when STORAGE_TYPE is not S3)
# GENERATOR_INPUT_DIR : local directory embedded in the generator image
#                       containing category/images and category/labels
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
