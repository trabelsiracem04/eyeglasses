#!/usr/bin/env python
"""Simple example of using the CelebA data loader."""

from landmarks.celeba_data_loader import get_celeba_dataloaders
from utils.visualization import save_sample_visualization


def main():
    # Load data
    print("Loading CelebA data...")
    train_loader, val_loader, test_loader = get_celeba_dataloaders(
        celeba_root="data/celebA_dataset",
        image_size=256,
        batch_size=32,
        num_workers=0,  # Set to 0 on Windows to avoid multiprocessing issues
        no_eyeglasses_only=False
    )

    # Get first batch
    print("\nGetting first batch...")
    images, landmarks = next(iter(train_loader))

    print(f"\nBatch loaded successfully!")
    print(f"  Images shape: {images.shape}")
    print(f"  Landmarks shape: {landmarks.shape}")
    print(f"  Image value range: [{images.min():.3f}, {images.max():.3f}]")
    print(f"  Landmarks value range: [{landmarks.min():.3f}, {landmarks.max():.3f}]")

    # Visualize
    print("\nSaving visualization...")
    save_sample_visualization("my_visualization.png", images, landmarks, num_samples=4)

    # Iterate through a few batches
    print("\nIterating through batches...")
    for batch_idx, (batch_images, batch_landmarks) in enumerate(train_loader):
        print(f"  Batch {batch_idx}: {batch_images.shape}")
        if batch_idx >= 4:
            break

    print("\nDone!")


if __name__ == "__main__":
    main()
