#!/usr/bin/env python
"""CLI runner for CelebA dataloaders."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from landmarks.celeba_data_loader import get_celeba_dataloaders, get_dataset_statistics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CelebA dataloaders and inspect batches.")
    parser.add_argument("--celeba-root", default="data/celebA_dataset", help="Path to CelebA root directory")
    parser.add_argument("--image-size", type=int, default=256, help="Output image size")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (0 is safest on Windows)")
    parser.add_argument(
        "--subset-size",
        type=int,
        default=None,
        help="Maximum samples to load (default: all)",
    )
    parser.add_argument(
        "--no-eyeglasses-only",
        action="store_true",
        help="Use only images without eyeglasses",
    )
    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="train",
        help="Which split to iterate",
    )
    parser.add_argument("--max-batches", type=int, default=3, help="How many batches to print")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    no_eyeglasses_only = args.no_eyeglasses_only

    print("Loading CelebA dataloaders...")
    train_loader, val_loader, test_loader = get_celeba_dataloaders(
        celeba_root=args.celeba_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        subset_size=args.subset_size,
        no_eyeglasses_only=no_eyeglasses_only,
    )

    stats = get_dataset_statistics(
        celeba_root=args.celeba_root,
        subset_size=args.subset_size,
        no_eyeglasses_only=no_eyeglasses_only,
    )
    print("\nDataset stats:")
    print(f"  Total: {stats['total']}")
    print(f"  Train: {stats['train']}")
    print(f"  Val:   {stats['val']}")
    print(f"  Test:  {stats['test']}")

    split_to_loader = {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
    }
    loader = split_to_loader[args.split]

    print(f"\nIterating split: {args.split}")
    if len(loader.dataset) == 0:
        print("Selected split has 0 samples with the current filters/subset.")
        return

    for batch_idx, (images, landmarks) in enumerate(loader):
        print(
            f"  Batch {batch_idx}: images={tuple(images.shape)} landmarks={tuple(landmarks.shape)} "
            f"img_range=[{images.min():.3f}, {images.max():.3f}]"
        )
        if batch_idx + 1 >= args.max_batches:
            break

    print("\nDone.")


if __name__ == "__main__":
    main()
