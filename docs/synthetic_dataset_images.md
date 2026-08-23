# Synthetic Dataset

Two containerized ECS tasks used by the AWS pipeline to generate and evaluate
synthetic object-detection training data:

- **`src/synthetic_dataset/generator/`** — creates synthetic images from real COCO images using a
  Stable Diffusion + ControlNet (Canny) pipeline.
- **`src/synthetic_dataset/evaluator/`** — trains/validates a YOLOv8 model on the synthetic images
  and reports mAP (on synthetic + held-out real test data) and FID (synthetic
  vs. real).

Both tasks are stateless, read all configuration from environment variables
injected by the ECS task definition / Step Functions container override, and
support sharding across multiple parallel task replicas.

## `generator/`

Loads a real image per category, extracts Canny edges as ControlNet
conditioning, and diffuses a synthetic replacement with the same layout
(so the original COCO bounding-box label stays valid).

**Input layout** (baked into the image, `GENERATOR_INPUT_DIR=/app/input`):
```
{GENERATOR_INPUT_DIR}/{category}/images/{name}.jpg
{GENERATOR_INPUT_DIR}/{category}/labels/{name}.txt
```

**Output layout:**
```
{OUTPUT_DIR}/{category}/train_images/{i:04d}.png
{OUTPUT_DIR}/{category}/labels/{i:04d}.txt
```

**Environment variables:**

| Variable | Description |
|---|---|
| `NUM_INFERENCE_STEPS` | Diffusion steps (int) |
| `RESOLUTION` | Square output resolution in pixels (int) |
| `SCHEDULER` | One of `Euler` \| `DDIM` \| `DPM` \| `UNIPC` |
| `TOTAL_IMAGES` | Total images to produce across all replicas (int) |
| `TOTAL_TASKS` | Number of parallel task replicas (int) |
| `TASK_INDEX` | 0-based index of this replica (int) |
| `BASE_SEED` | Base seed for reproducible diffusion noise (int, default `42`) |
| `STORAGE_TYPE` | `S3` \| `EBS` \| `EFS` (default `EBS`) |
| `DATA_BUCKET_NAME` | S3 bucket name (required when `STORAGE_TYPE=S3`) |
| `CONFIG_ENCODED` | Encoded config string used for output/result paths |

Sharding: each replica generates `⌊TOTAL_IMAGES/TOTAL_TASKS⌋` images (the
first *remainder* replicas take one extra image) and writes them at a global
index offset, so file names never collide across tasks. Each image gets its
own seed (`BASE_SEED + global_idx`) for run-to-run reproducibility.

## `evaluator/`

Trains a single YOLOv8 model on all categories combined, then reports:

- **`validate()`** — mAP50 / mAP75 / mAP / precision / recall on the
  synthetic validation split.
- **`calculate_fid()`** — FID (via `torch-fidelity`) between held-out real
  test images and synthetic images, per category and averaged.
- **`test()`** — mAP50 / mAP75 / mAP / precision / recall on real,
  held-out test images (capped at 50 images/category), combined across
  categories.

**Expected generator output** (read as training data):
```
EBS/EFS: {DATA_MOUNT_PATH}/{category}/train_images/{i:04d}.png
         {DATA_MOUNT_PATH}/{category}/labels/{i:04d}.txt
S3:      {DATA_MOUNT_PATH}/{DATA_BUCKET_NAME}/{category}/train_images/{i:04d}.png
         {DATA_MOUNT_PATH}/{DATA_BUCKET_NAME}/{category}/labels/{i:04d}.txt
```

**Expected embedded test set** (baked into the image, for FID/`test()`):
```
{EVALUATOR_INPUT_DIR}/{category}/test_images/{name}.jpg|.png
{EVALUATOR_INPUT_DIR}/{category}/test_labels/{name}.txt
```

**Environment variables:**

| Variable | Description |
|---|---|
| `STORAGE_TYPE` | `S3` \| `EBS` \| `EFS` (default `EBS`) |
| `DATA_BUCKET_NAME` | S3 bucket name (required when `STORAGE_TYPE=S3`) |
| `DATA_MOUNT_PATH` | Mounted filesystem root for training data (default `/data`) |
| `CONFIG_ENCODED` | Encoded config string written by the generator |
| `RESULTS_BUCKET` | S3 bucket for evaluation results (default `pipeline-results`) |
| `EXECUTION_ID` | Execution identifier shared with the metrics Lambda |
| `SPLIT_SEED` | Fixed seed for synthetic/test splits (default `42`) |
| `TOTAL_IMAGES` | Total number of images generated (used to size the FID sample) |
| `RESOLUTION` | Image size used for training/validation |

Categories evaluated are defined in [`evaluator/constants.py`](evaluator/constants.py)
(`CATEGORIES = ["airplane", "bus", "horse"]`) and must match the categories
produced by the generator.

## Local development

Each task has its own dependency file (`generator_requirements.txt`,
`evaluator_requirements.txt`) — install the one matching the task you're
working on inside a virtualenv, in addition to the shared
[`requirements.txt`](../../requirements.txt) at the repo root.

## Building and publishing the images

### Build

```bash
cd src/synthetic_dataset

sudo docker build ./generator -t synthetic-dataset-generator:2026.03.21.2
sudo docker build ./evaluator -t synthetic-dataset-evaluator:2026.03.25.1
```

### Push to an AWS ECR repository

Authenticate Docker against ECR:
```bash
aws ecr get-login-password --region <region> \
  | sudo docker login --username AWS --password-stdin "<account>.dkr.ecr.<region>.amazonaws.com"

docker images
```

Tag and push the generator image:
```bash
sudo docker tag "$(sudo docker images -q synthetic-dataset-generator:<version>)" \
  <account>.dkr.ecr.<region>.amazonaws.com/synthetic-dataset-generator:<version>

sudo docker push <account>.dkr.ecr.<region>.amazonaws.com/synthetic-dataset-generator:<version>
```

Tag and push the evaluator image:
```bash
sudo docker tag "$(sudo docker images -q synthetic-dataset-evaluator:<version>)" \
  <account>.dkr.ecr.<region>.amazonaws.com/synthetic-dataset-evaluator:<version>

sudo docker push <account>.dkr.ecr.<region>.amazonaws.com/synthetic-dataset-evaluator:<version>
```
