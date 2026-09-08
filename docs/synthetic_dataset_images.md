# Synthetic Dataset

Two containerized ECS tasks used by the AWS pipeline to generate and evaluate
synthetic object-detection training data:

- **`src/synthetic_dataset/generator/`** — creates synthetic images from real COCO images using a
  Stable Diffusion + ControlNet (Canny) pipeline.
- **`src/synthetic_dataset/evaluator/`** — trains/validates a YOLOv8 model on the synthetic images
  and reports mAP (on synthetic + held-out real test data) and FID (synthetic
  vs. real).

Both tasks are **stateless** and read all configuration from environment variables
injected by the ECS task definition / Step Functions container override. The generator
supports sharding across multiple parallel task replicas.

## Dataset images and Docker images

The source and test images are copied into the generator and evaluator Docker images
at build time. Keeping them in the images avoids downloading the datasets when an ECS
task starts, which removes download latency from the pipeline and keeps each task
self-contained at runtime.

The image files are intentionally not committed to this repository. Including third-party dataset images in the repository would increase its size and may violate their distribution terms. Only the download and annotation scripts are versioned; the generated image and label files must be downloaded locally before building the Docker images.

Use [`data/coco_downloader.py`](../data/coco_downloader.py) to prepare the required
COCO inputs, for **reproducibility**. First, download the `instances_train2017.json`
annotation file from the [COCO dataset downloads page](https://cocodataset.org/#download)
and place it under `data/annotations/`. Then set the script's configuration
constants and run it twice (generator images and evaluator images) for each class needed:

- `CLASS_NAME` — the COCO class to download (e.g. `CLASS_NAME = 'stop sign'`).
- **Generator images** (used as ControlNet/Canny-edge input): `START_INDEX = 0`,
  `NUM_IMAGES = 100`.
- **Evaluator test images** (held-out real images for `test()`/FID): `START_INDEX = 100`,
  `NUM_IMAGES = 50`.

The script downloads images plus YOLO-format labels into `data/<class>/images`
and `data/<class>/labels`. Move (or re-run with adjusted output paths) these
files into the layout expected by each Docker build:

- Generator inputs under `src/synthetic_dataset/generator/input/<class>/images`
  and `src/synthetic_dataset/generator/input/<class>/labels`.
- Evaluator test inputs under `src/synthetic_dataset/evaluator/input/<class>/test_images`
  and `src/synthetic_dataset/evaluator/input/<class>/test_labels`.

Additional download scripts can be added to support other datasets in the future.
Then build the images as described below.

The downloaded datasets are under Git ignore and are build-time assets only.

The module is extensible with respect to image classes:
new classes can be added to the supported-class mappings and selected through
`CLASSES`, provided that the corresponding annotated inputs are available for both
the generator and the evaluator.

## Generator (`generator/`)

For every requested class, loads real images, extracts Canny edges as
ControlNet conditioning, and diffuses synthetic replacements with the same
layout (so the original COCO bounding-box labels stay valid). Input images are
assigned across task replicas deterministically; each generated image uses the
seed `BASE_SEED + global_idx`.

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
| `TASK_INDEX` | Index of this replica (int) |
| `BASE_SEED` | Base seed for reproducible diffusion noise (int, default `42`) |
| `STORAGE_TYPE` | `S3` \| `EBS` \| `EFS` (default `EBS`) |
| `DATA_BUCKET_NAME` | S3 bucket name (required when `STORAGE_TYPE=S3`) |
| `CONFIG_ENCODED` | Encoded config string used for output/result paths |
| `CLASSES` | Comma-separated COCO classes to generate; each must be supported by [`src/synthetic_dataset/generator/constants.py`](../src/synthetic_dataset/generator/constants.py) |

Sharding: each replica generates `⌊TOTAL_IMAGES/TOTAL_TASKS⌋` images (the
first *remainder* replicas take one extra image) and writes them at a global
index offset, so file names never collide across tasks. `TOTAL_IMAGES` is the
per-class image budget: every selected class receives that total across all
replicas.

## Evaluator (`evaluator/`)

Trains a single `yolov8n.pt` model for 100 epochs on all requested categories
combined. The evaluator creates a temporary 80/20 train/validation split using
`SPLIT_SEED`, prefixes image names with their category, and remaps YOLO label
class IDs to the order supplied in `CLASSES`. It then reports:

- **`validate()`** — mAP50 / mAP75 / mAP / precision / recall on the
  synthetic validation split.
- **`calculate_fid()`** — FID (via `torch-fidelity`) between embedded real
  test images and synthetic images, per category and averaged.
- **`test()`** — mAP50 / mAP75 / mAP / precision / recall on real,
  embedded test images (capped at 50 images per category), combined across
  categories with the same class-ID remapping.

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
| `RESULTS_BUCKET` | S3 bucket for evaluation results (default `pipeline-results` OOB resource) |
| `SPLIT_SEED` | Fixed seed for synthetic/test splits (default `42`) |
| `TOTAL_IMAGES` | Total number of images generated (used to size the FID sample) |
| `RESOLUTION` | Image size used for training/validation |
| `CLASSES` | Required comma-separated COCO classes; unsupported classes are ignored |

The selected classes must be generated by the generator and have matching
embedded evaluator inputs. Supported evaluator classes are defined in
[`src/synthetic_dataset/evaluator/constants.py`](../src/synthetic_dataset/evaluator/constants.py).

Evaluation writes `results/{CONFIG_ENCODED}/eval_metrics.json` to
`RESULTS_BUCKET`. The result includes synthetic validation metrics, aggregate
and per-class FID, aggregate real-test metrics, and RAM snapshots captured
after model loading, training, validation, and testing.

## Building and publishing the images

### Build

```bash
cd src/synthetic_dataset

sudo docker build ./generator -t synthetic-dataset-generator:<version>
sudo docker build ./evaluator -t synthetic-dataset-evaluator:<version>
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

### Register the published image versions

After both images have been pushed, update
[`src/aws/constants.py`](../src/aws/constants.py) with the exact ECR repository
names and tags that were published:

```python
GENERATOR_IMAGE_REPO: str = "<generator-repository-name>"
GENERATOR_IMAGE_VERSION: str = "<generator-image-tag>"
EVALUATOR_IMAGE_REPO: str = "<evaluator-repository-name>"
EVALUATOR_IMAGE_VERSION: str = "<evaluator-image-tag>"
```

The repository values must contain only the ECR repository name, without the AWS account, region, registry hostname, or image tag. The version values must match the image tags exactly. `src/aws/config_to_iac.py` imports these constants when it generates the CloudFormation template, so keeping them in sync with the pushed images is required for automatically generated stacks to start the intended containers.
