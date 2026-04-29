import json
import os
import random
from pathlib import Path
from typing import Dict
import yaml


_VAL_FRACTION: float = 0.2
SPLIT_SEED: int = int(os.getenv("SPLIT_SEED"))

_s3_client = None


def _get_s3():
    global _s3_client
    if _s3_client is None:
        import boto3
        _s3_client = boto3.client("s3")
    return _s3_client


def split_dataset(
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
) -> None:
    """
    Create a train/val split under *output_dir* using symlinks.

    The split ratio is controlled by _VAL_FRACTION and the shuffle order is
    fixed for the lifetime of the process by SPLIT_SEED (randomised at import
    time so each run produces a different but internally consistent split).

    Produces:
      output_dir/images/train/  - symlinks to training images
      output_dir/images/val/    - symlinks to validation images
      output_dir/labels/train/  - symlinks to training labels
      output_dir/labels/val/    - symlinks to validation labels
    """
    image_files = sorted(p for p in images_dir.iterdir())
    if not image_files:
        raise FileNotFoundError(f"No images found in {images_dir}")

    rng = random.Random(SPLIT_SEED)
    shuffled = list(image_files)
    rng.shuffle(shuffled)

    split_idx = max(1, int(len(shuffled) * (1 - _VAL_FRACTION)))
    splits = {"train": shuffled[:split_idx], "val": shuffled[split_idx:]}

    print(f"Splitting dataset with {len(image_files)} images into train={len(splits['train'])} and val={len(splits['val'])} using seed {SPLIT_SEED}")

    for split_name, split_files in splits.items():
        (output_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)

        for img_path in split_files:
            stem = img_path.stem
            dst_img = output_dir / "images" / split_name / img_path.name
            if not dst_img.exists():
                os.symlink(img_path.resolve(), dst_img)

            lbl_src = labels_dir / f"{stem}.txt"
            if lbl_src.exists():
                dst_lbl = output_dir / "labels" / split_name / f"{stem}.txt"
                if not dst_lbl.exists():
                    os.symlink(lbl_src.resolve(), dst_lbl)


def write_data_yaml(
    path: Path,
    dataset_root: str,
    category: str,
    train_dir: str = "images/train",
    val_dir: str = "images/val",
) -> None:
    """Write a YOLO data.yaml for a single-class synthetic dataset."""
    data = {
        "path": dataset_root,
        "train": train_dir,
        "val": val_dir,
        "nc": 1,
        "names": [category],
    }
    print(f"Writing data.yaml to {path} with content:\n{yaml.dump(data)}")
    with open(path, "w") as f:
        yaml.dump(data, f)


def save_results(metrics: Dict, config_encoded: str) -> str:
    """Persist evaluation metrics to S3."""
    bucket = os.environ.get("RESULTS_BUCKET", "pipeline-results")
    key = f"results/{config_encoded}/eval_metrics.json"
    _get_s3().put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(metrics, indent=2, default=str),
        ContentType="application/json",
    )
    return f"s3://{bucket}/{key}"