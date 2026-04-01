"""
Model evaluation script for facial landmark detection.

Uses the trained checkpoint to evaluate landmark metrics on validation/test splits.
Style and output format follow scripts/test_celeba_integration.py.

Usage:
    python landmarks/test_marks.py
    python landmarks/test_marks.py --config configs/training_config.yaml --checkpoint checkpoints/best_model.pth
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from landmarks.celeba_data_loader import get_celeba_dataloaders
from landmarks.model import create_model
from utils.metrics import (
    compute_auc,
    compute_mae,
    compute_mse,
    compute_nme,
    compute_per_landmark_errors,
)


def _load_config(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _evaluate_loader(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    split_name: str,
    max_batches: int | None = None,
) -> dict:
    """Evaluate one split and return aggregate metrics."""
    model.eval()

    mse_vals = []
    mae_vals = []
    nme_vals = []
    auc_vals = []
    per_landmark_accumulator = []
    landmark_names = None

    with torch.no_grad():
        for batch_idx, (images, landmarks) in enumerate(loader):
            images = images.to(device)
            targets = landmarks.to(device).view(landmarks.size(0), -1)  # [B, 10]
            predictions = model(images)

            mse_vals.append(float(compute_mse(predictions, targets).item()))
            mae_vals.append(float(compute_mae(predictions, targets).item()))
            nme_vals.append(float(compute_nme(predictions, targets).item()))

            auc, _ = compute_auc(predictions, targets)
            auc_vals.append(float(auc))

            per_landmark, names = compute_per_landmark_errors(predictions, targets)
            per_landmark_accumulator.append(per_landmark)
            landmark_names = names

            if max_batches is not None and (batch_idx + 1) >= max_batches:
                break

    if not mse_vals:
        raise RuntimeError(f"No batches found for split: {split_name}")

    per_landmark_mean = np.mean(np.array(per_landmark_accumulator), axis=0).tolist()

    return {
        "split": split_name,
        "mse": float(np.mean(mse_vals)),
        "mae": float(np.mean(mae_vals)),
        "nme": float(np.mean(nme_vals)),
        "auc": float(np.mean(auc_vals)),
        "per_landmark_mae": per_landmark_mean,
        "landmark_names": landmark_names,
        "num_batches": len(mse_vals),
    }


def _print_split_metrics(metrics: dict) -> None:
    print("\n" + "=" * 70)
    print(f"{metrics['split'].upper()} METRICS")
    print("=" * 70)
    print(f"Batches evaluated: {metrics['num_batches']}")
    print(f"MSE: {metrics['mse']:.6f}")
    print(f"MAE: {metrics['mae']:.6f}")
    print(f"NME: {metrics['nme']:.4f}%")
    print(f"AUC: {metrics['auc']:.6f}")

    print("\nPer-landmark MAE:")
    for name, value in zip(metrics["landmark_names"], metrics["per_landmark_mae"]):
        print(f"  - {name}: {value:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained landmark model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to training config",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best_model.pth",
        help="Path to trained checkpoint",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["val", "test", "both"],
        default="both",
        help="Which split to evaluate",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional limit for quick testing",
    )
    parser.add_argument(
        "--subset-size",
        type=int,
        default=None,
        help="Optional subset override for faster evaluation",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Optional DataLoader workers override",
    )
    args = parser.parse_args()

    config_path = PROJECT_ROOT / args.config
    checkpoint_path = PROJECT_ROOT / args.checkpoint

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print("\n" + "=" * 70)
    print("Landmark Model Evaluation")
    print("=" * 70)
    print(f"Config: {config_path}")
    print(f"Checkpoint: {checkpoint_path}")

    config = _load_config(config_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Build loaders using training config values
    subset_size = args.subset_size if args.subset_size is not None else config["data"].get("subset_size", None)
    num_workers = args.num_workers if args.num_workers is not None else config["device"].get("num_workers", 0)

    train_loader, val_loader, test_loader = get_celeba_dataloaders(
        celeba_root=config["paths"]["dataset_root"],
        image_size=config["data"]["image_size"],
        batch_size=config["training"]["batch_size"],
        num_workers=num_workers,
        subset_size=subset_size,
        no_eyeglasses_only=config["data"].get("filter_eyeglasses", True),
        train_ratio=config["data_split"].get("train", 0.7),
        val_ratio=config["data_split"].get("val", 0.15),
        test_ratio=config["data_split"].get("test", 0.15),
    )
    del train_loader

    # Load model and checkpoint
    model, _ = create_model(device=device, num_landmarks=config["model"].get("num_landmarks", 5))
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print("Model checkpoint loaded successfully")

    if args.split in {"val", "both"}:
        val_metrics = _evaluate_loader(
            model=model,
            loader=val_loader,
            device=device,
            split_name="validation",
            max_batches=args.max_batches,
        )
        _print_split_metrics(val_metrics)

    if args.split in {"test", "both"}:
        test_metrics = _evaluate_loader(
            model=model,
            loader=test_loader,
            device=device,
            split_name="test",
            max_batches=args.max_batches,
        )
        _print_split_metrics(test_metrics)

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE [OK]")
    print("=" * 70)


if __name__ == "__main__":
    main()
