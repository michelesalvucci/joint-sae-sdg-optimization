# ─── Base image: PyTorch + CUDA 12.1 (matches the GPU AMI used by ECS) ───────
FROM pytorch/pytorch:2.1.2-cuda12.1-cudnn8-runtime

# System libraries required by OpenCV (even the headless build needs libgl1)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ─── Python dependencies ──────────────────────────────────────────────────────
# torch/numpy are already in the base image.
# opencv-python-headless avoids pulling in X11 display libraries.
COPY generator_requirements.txt ./generator_requirements.txt
RUN pip install --no-cache-dir -r generator_requirements.txt

# ─── Pre-download model weights ───────────────────────────────────────────────
# Baking models into the image makes ECS tasks self-contained: no cold-download
# on every run and no outbound traffic per task invocation.
RUN python - <<'PYEOF'
from diffusers import ControlNetModel, StableDiffusionControlNetPipeline
import torch
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-canny",
    torch_dtype=torch.float16,
)
StableDiffusionControlNetPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    controlnet=controlnet,
    torch_dtype=torch.float16,
)
PYEOF

# ─── Application source ───────────────────────────────────────────────────────
COPY *.py /app/generator/
COPY input/ /app/input/

# HF_HOME keeps the cached weights inside the image layer above.
# GENERATOR_INPUT_DIR points at the embedded source dataset used by the generator.
ENV PYTHONPATH=/app \
    HF_HOME=/root/.cache/huggingface \
    GENERATOR_INPUT_DIR=/app/input

# ─── Entrypoint ───────────────────────────────────────────────────────────────
# All hyper-parameters and sharding settings are injected as env-vars by the
# ECS task definition / Step Functions container override at runtime.
CMD ["python", "-c", "from generator.generator import run_config; run_config()"]
