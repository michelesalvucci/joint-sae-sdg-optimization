# ─── Base image: PyTorch + CUDA 12.1 (matches the GPU AMI used by ECS) ───────
FROM pytorch/pytorch:2.1.2-cuda12.1-cudnn8-runtime

# System libraries required by OpenCV (even the headless build needs libgl1)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ─── Python dependencies ──────────────────────────────────────────────────────
# Torch comes from the base image.
# NumPy is pinned in evaluator_requirements.txt because Torch 2.1.x can fail at
# runtime if pip resolves a NumPy 2.x build into the container.
COPY evaluator_requirements.txt ./evaluator_requirements.txt
RUN pip install --no-cache-dir -r evaluator_requirements.txt

# ─── Pre-download model weights ───────────────────────────────────────────────
# Baking YOLOv8n weights into the image makes ECS tasks self-contained: no
# cold-download on every run and no outbound traffic per task invocation.
RUN python - <<'PYEOF'
from ultralytics import YOLO
YOLO("yolov8n.pt")
PYEOF

# ─── Application source ───────────────────────────────────────────────────────
COPY *.py /app/evaluator/
COPY input/ /app/input/

# PYTHONPATH lets Python resolve 'from src.synthetic_dataset.evaluator…' imports
ENV PYTHONPATH=/app

# ─── Entrypoint ───────────────────────────────────────────────────────────────
# All storage and execution settings are injected as env-vars by the
# ECS task definition / Step Functions container override at runtime.
CMD ["python", "-m", "evaluator.yolo_eval"]
