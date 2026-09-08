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

---

## AWS deployment prerequisites

Before running the AWS-backed optimization (`main`, `model-only`, `cloud-only`), a few
account-specific resources must be created and configured.

### 1. Create the out-of-band S3 results bucket

[`src/aws/resources/out-of-band-resources.json`](../src/aws/resources/out-of-band-resources.json)
is a CloudFormation template that provisions the S3 bucket used to store pipeline
results (and the ECR repositories for the generator/evaluator images). It must be
deployed once, before any optimization run, and outside of the per-candidate stack
lifecycle (hence "out-of-band").

S3 bucket names are globally unique across all AWS accounts, so the `BucketName`
(and, if desired, the ECR `RepositoryName` values) in this template must be changed
to a name that is not already taken before deploying it, e.g.:

```json
"BucketName": "<your-unique-prefix>-pipeline-results"
```

### 2. Update `src/aws/constants.py`

After deploying the out-of-band stack, update
[`src/aws/constants.py`](../src/aws/constants.py) so the generated CloudFormation
stacks match the deployed resources:

- `RESULTS_BUCKET_NAME` — must match the `BucketName` used in
  `out-of-band-resources.json`.
- `STACK_NAME` — the CloudFormation stack name to use for the per-candidate
  deployments generated during optimization.
- `GENERATOR_IMAGE_REPO` / `GENERATOR_IMAGE_VERSION` and
  `EVALUATOR_IMAGE_REPO` / `EVALUATOR_IMAGE_VERSION` — the published ECR
  repository names and tags for the generator/evaluator Docker images, as
  described in [`synthetic_dataset_images.md`](synthetic_dataset_images.md#register-the-published-image-versions).
- `AZ_SUBNETS` — only needed if deploying to a region other than `eu-central-1`
  (the default). Update the availability zone names and CIDR blocks to match the
  target region's zones, e.g.:

  ```python
  AZ_SUBNETS = [
      ("A", "<region>a", "10.0.1.0/24"),
      ("B", "<region>b", "10.0.2.0/24"),
      ("C", "<region>c", "10.0.3.0/24"),
  ]
  ```

  Changing the region does not automatically update the instance/storage prices
  used for the cost objective: the hourly rates and storage costs in
  [`src/aws/utils.py`](../src/aws/utils.py) (`INSTANCE_HOURLY_RATE`,
  `STORAGE_COST_GB_MONTH`, and the related request/IOPS constants) are hardcoded
  for `eu-central-1` and should, in principle, be updated to match the pricing of
  the newly selected region.
