"""
ControlNet-based image generator.

Instead of generating images from a text prompt alone, this module takes COCO
filtered images as structural input and uses Stable Diffusion + ControlNet
(Canny edge conditioning) to replace the pixels while preserving the exact
position of every object.

All hyper-parameters and sharding settings are read from environment variables
injected by the ECS task definition / container override:

  NUM_INFERENCE_STEPS            – diffusion steps (int)
  RESOLUTION                     – square output resolution in pixels (int)
  SCHEDULER                      – one of Euler | DDIM | DPM | UNIPC
  TOTAL_IMAGES                   – total images to produce across all replicas (int)
  TOTAL_TASKS                    – number of parallel task replicas (int)
  TASK_INDEX                     – 0-based index of this replica (int)
  BASE_SEED                      – base seed for reproducible diffusion noise (int, default: 42)
  COMPUTE_UNITS                  – GPU/compute units available to this task (int)
  STORAGE_TYPE                   – "S3" | "EBS" | "EFS"  (default: EBS)
  CONFIG_ENCODED                 – encoded config string written by the generator (for output path)

Sharding: each replica generates ⌊TOTAL_IMAGES/TOTAL_TASKS⌋ images (the first
*remainder* replicas take one extra image), and writes them at a global index
offset so file names never collide across tasks.

Input  : images/labels embedded in the container image under the local input root.
Process: Canny edge extraction → ControlNet conditioning → SD generation.
Output : synthetic images + copied labels.
Labeling: original COCO .txt labels (YOLO format, class index 0) are copied
          as-is — no teacher needed.

Directory layout expected for inputs (COCO download):
    {GENERATOR_INPUT_DIR}/{category}/images/{name}.jpg
    {GENERATOR_INPUT_DIR}/{category}/labels/{name}.txt

Directory layout written for outputs:
    {OUTPUT_DIR}/{category}/train_images/{i:04d}.png
    {OUTPUT_DIR}/{category}/labels/{i:04d}.txt
"""

import io
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import (
    ControlNetModel,
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerDiscreteScheduler,
    StableDiffusionControlNetPipeline,
    UniPCMultistepScheduler,
)
from PIL import Image

from .constants import (
    CONTROLNET_CONDITIONING_SCALE,
    GENERATOR_INPUT_DIR,
    DATA_BUCKET_NAME,
    GUIDANCE_SCALE,
    OUTPUT_DIR,
    PROMPT_BY_CATEGORY,
    STORAGE_TYPE,
)


# ── env-var helpers ───────────────────────────────────────────────────────────

def _env_int(name: str) -> int:
    val = os.environ.get(name)
    if val is None:
        raise RuntimeError(f"Required environment variable '{name}' is not set")
    return int(val)


def _env_float(name: str) -> float:
    val = os.environ.get(name)
    if val is None:
        raise RuntimeError(f"Required environment variable '{name}' is not set")
    return float(val)


# ── helpers ───────────────────────────────────────────────────────────────────
_s3_client = None


def _get_s3():
    """Return a lazily-initialised boto3 S3 client (module-level singleton)."""
    global _s3_client
    if _s3_client is None:
        import boto3
        _s3_client = boto3.client("s3")
    return _s3_client


def _build_canny(image: Image.Image, low: int = 100, high: int = 200) -> Image.Image:
    """Extract Canny edges from a PIL image and return a 3-channel PIL image."""
    arr = np.array(image)
    edges = cv2.Canny(arr, low, high)
    edges_rgb = np.stack([edges, edges, edges], axis=2)
    return Image.fromarray(edges_rgb)


def _build_pipeline(scheduler_name: str) -> StableDiffusionControlNetPipeline:
    """Load the ControlNet + SD pipeline and apply the requested scheduler."""
    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/sd-controlnet-canny",
        torch_dtype=torch.float16,
    )
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        controlnet=controlnet,
        torch_dtype=torch.float16,
    )

    if scheduler_name == "Euler":
        pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    elif scheduler_name == "DDIM":
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    elif scheduler_name == "DPM":
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    elif scheduler_name == "UNIPC":
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

    return pipe.to("cuda")


# ── public API ────────────────────────────────────────────────────────────────
def run_config() -> dict:
    """
    Generate synthetic images using ControlNet (Canny), reading all
    hyper-parameters and sharding settings from environment variables.

    Sharding
    --------
    TOTAL_IMAGES images are distributed across TOTAL_TASKS replicas.
    This replica (TASK_INDEX) generates its fair share and writes output
    files at the correct global index offset so names never collide.

    Returns
    -------
    dict with keys: runtime_s, map (always None), dataset_info (nc + names).
    """
    # ── read config from env ───────────────────────────────────────────────────
    num_inference_steps           = _env_int("NUM_INFERENCE_STEPS")
    resolution                    = _env_int("RESOLUTION")
    scheduler_name                = os.environ.get("SCHEDULER")
    total_images                  = _env_int("TOTAL_IMAGES")
    total_tasks                   = _env_int("TOTAL_TASKS")
    task_index                    = _env_int("TASK_INDEX")
    base_seed                     = int(os.environ.get("BASE_SEED", "42"))
    config_encoded                = os.environ.get("CONFIG_ENCODED")

    print(f"Running config: {config_encoded} (base_seed={base_seed})")

    # ── sharding: compute this task's slice ────────────────────────────────────
    images_per_task  = total_images // total_tasks
    remainder        = total_images % total_tasks
    this_task_count  = images_per_task + (1 if task_index < remainder else 0)
    this_task_offset = task_index * images_per_task + min(task_index, remainder)

    pipe = _build_pipeline(scheduler_name)

    start = time.time()
    dataset_info: dict = {}

    for category, prompt in PROMPT_BY_CATEGORY.items():
        images_dir = GENERATOR_INPUT_DIR / category / "images"
        source_labels_dir = GENERATOR_INPUT_DIR / category / "labels"
        paths = sorted(p for p in images_dir.iterdir())
        source_images = paths[this_task_offset : this_task_offset + this_task_count]

        print(f"Generating {this_task_count} images for category '{category}'")
        dataset_info[category] = {"nc": 1, "names": [category]}

        # ── EBS-only setup (S3 needs no local output dirs) ────────────────────
        if STORAGE_TYPE != "S3":
            out_img_dir = Path(OUTPUT_DIR) / category / "train_images"
            out_lbl_dir = Path(OUTPUT_DIR) / category / "labels"
            out_img_dir.mkdir(parents=True, exist_ok=True)
            out_lbl_dir.mkdir(parents=True, exist_ok=True)

        for i, img_source in enumerate(source_images):
            """
            Every image has its own seed
            global_idx makes the seed unique at a global level, even with parallel tasks.
            - avoid seed collisions between different replicas during simultaneous execution
            - maintain run-to-run reproducibility.
            """
            global_idx = this_task_offset + i
            image_seed = base_seed + global_idx
            generator = torch.Generator(device="cuda").manual_seed(image_seed)

            # ── 1. Load source image ───────────────────────────────────────────
            original = Image.open(img_source).convert("RGB").resize((resolution, resolution))

            # ── 2. Build Canny conditioning image ─────────────────────────────
            canny_control = _build_canny(original)

            # ── 3. Generate synthetic image ────────────────────────────────────
            synthetic = pipe(
                prompt,
                image=canny_control,
                num_inference_steps=num_inference_steps,
                guidance_scale=GUIDANCE_SCALE,
                height=resolution,
                width=resolution,
                controlnet_conditioning_scale=CONTROLNET_CONDITIONING_SCALE,
                generator=generator,
            ).images[0]

            # ── 4. Save synthetic image ────────────────────────────────────────
            if STORAGE_TYPE == "S3":
                buf = io.BytesIO()
                synthetic.save(buf, format="PNG")
                _get_s3().put_object(
                    Bucket=DATA_BUCKET_NAME,
                    Key=f"{category}/train_images/{global_idx:04d}.png",
                    Body=buf.getvalue(),
                )
            else:
                synthetic.save(out_img_dir / f"{global_idx:04d}.png")

            # ── 5. Copy original COCO label ────────────────────────────────────
            if STORAGE_TYPE == "S3":
                src_label = source_labels_dir / f"{img_source.stem}.txt"
                dest_label_key = f"{category}/labels/{global_idx:04d}.txt"
                label_body = src_label.read_bytes() if src_label.exists() else b""
                _get_s3().put_object(Bucket=DATA_BUCKET_NAME, Key=dest_label_key, Body=label_body)
            else:
                src_label = source_labels_dir / (img_source.stem + ".txt")
                dest_label = out_lbl_dir / f"{global_idx:04d}.txt"
                if src_label.exists():
                    shutil.copy(src_label, dest_label)
                else:
                    dest_label.write_text("")   # no annotation for this image

    runtime = time.time() - start

    return {
        "runtime_s": runtime,
        "map": None,
        "dataset_info": dataset_info,
    }
