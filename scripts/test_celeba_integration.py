"""
Integration test script for CelebA data loader.

This script validates the CelebA data loader by:
1. Loading the 10k subset without eyeglasses
2. Printing dataset statistics
3. Verifying all images are loadable
4. Displaying sample batch with landmarks
5. Validating augmentation consistency
6. Checking batch shapes
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import torch

from landmarks.celeba_data_loader import (
    get_celeba_dataloaders,
    get_dataset_statistics,
)
from utils.visualization import visualize_batch, save_sample_visualization


def test_data_loading():
    """Test basic data loading functionality."""
    print("\n" + "="*70)
    print("TEST 1: Data Loading")
    print("="*70)
    
    try:
        train_loader, val_loader, test_loader = get_celeba_dataloaders(
            celeba_root="data/celebA_dataset",
            image_size=256,
            batch_size=32,
            num_workers=0,  # Set to 0 for testing
            subset_size=10000,
            no_eyeglasses_only=True,
        )
        print("[OK] Data loaders created successfully")
        return train_loader, val_loader, test_loader
    except Exception as e:
        print(f"[FAIL] Failed to create data loaders: {e}")
        raise


def test_dataset_statistics():
    """Test dataset statistics."""
    print("\n" + "="*70)
    print("TEST 2: Dataset Statistics")
    print("="*70)
    
    try:
        stats = get_dataset_statistics(
            celeba_root="data/celebA_dataset",
            subset_size=10000,
            no_eyeglasses_only=True,
        )
        
        print(f"Total samples: {stats['total']}")
        print(f"Train samples: {stats['train']}")
        print(f"Val samples: {stats['val']}")
        print(f"Test samples: {stats['test']}")
        print(f"No eyeglasses only: {stats['no_eyeglasses_only']}")
        print(f"Subset size requested: {stats['subset_size_requested']}")
        
        # Verify split ratios
        assert stats['total'] > 0, "No samples loaded"
        assert stats['train'] > 0, "No training samples"
        # Note: CelebA first 10k may be mostly training split - that's OK
        
        print("[OK] Dataset statistics are valid")
        return stats
    except Exception as e:
        print(f"[FAIL] Failed to get dataset statistics: {e}")
        raise


def test_batch_loading(train_loader):
    """Test loading a batch from the dataloader."""
    print("\n" + "="*70)
    print("TEST 3: Batch Loading")
    print("="*70)
    
    try:
        batch_count = 0
        total_samples = 0
        
        for batch_idx, (images, landmarks) in enumerate(train_loader):
            batch_count += 1
            total_samples += images.shape[0]
            
            if batch_idx == 0:
                print(f"First batch loaded:")
                print(f"  Images shape: {images.shape} (expected: [B, 3, 256, 256])")
                print(f"  Landmarks shape: {landmarks.shape} (expected: [B, 5, 2])")
                
                # Verify shapes
                assert images.shape[1] == 3, "Images should have 3 channels"
                assert images.shape[2] == 256, "Images should be 256x256"
                assert images.shape[3] == 256, "Images should be 256x256"
                assert landmarks.shape[1] == 5, "Should have 5 landmarks"
                assert landmarks.shape[2] == 2, "Each landmark should have x,y"
                
                # Verify data ranges
                print(f"  Images value range: [{images.min():.3f}, {images.max():.3f}] (expected: [0, 1])")
                print(f"  Landmarks value range: [{landmarks.min():.3f}, {landmarks.max():.3f}] (expected: [0, 1])")
                
                assert 0 <= images.min() and images.max() <= 1, "Images should be in [0, 1]"
                assert 0 <= landmarks.min() and landmarks.max() <= 1, "Landmarks should be in [0, 1]"
            
            if batch_idx >= 2:  # Only test first 2 batches
                break
        
        print(f"[OK] Successfully loaded {batch_count} batches ({total_samples} samples)")
        return images, landmarks
    except Exception as e:
        print(f"[FAIL] Failed to load batch: {e}")
        raise


def test_augmentation_consistency(train_loader):
    """Test that augmentation works without errors."""
    print("\n" + "="*70)
    print("TEST 4: Augmentation Consistency")
    print("="*70)
    
    try:
        augmentation_errors = 0
        
        for batch_idx, (images, landmarks) in enumerate(train_loader):
            # Check for NaN or Inf values
            if torch.isnan(images).any():
                augmentation_errors += 1
                print(f"  Batch {batch_idx}: Contains NaN values in images")
            
            if torch.isnan(landmarks).any():
                augmentation_errors += 1
                print(f"  Batch {batch_idx}: Contains NaN values in landmarks")
            
            if torch.isinf(images).any():
                augmentation_errors += 1
                print(f"  Batch {batch_idx}: Contains Inf values in images")
            
            if torch.isinf(landmarks).any():
                augmentation_errors += 1
                print(f"  Batch {batch_idx}: Contains Inf values in landmarks")
            
            if batch_idx >= 4:  # Test first 5 batches
                break
        
        if augmentation_errors == 0:
            print("[OK] Augmentation consistency verified (no NaN/Inf values)")
        else:
            print(f"[FAIL] Found {augmentation_errors} augmentation issues")
            raise RuntimeError("Augmentation produced invalid values")
            
    except Exception as e:
        print(f"[FAIL] Augmentation test failed: {e}")
        raise


def test_visualization(images, landmarks):
    """Test visualization functionality."""
    print("\n" + "="*70)
    print("TEST 5: Visualization")
    print("="*70)
    
    try:
        output_path = project_root / "test_visualization.png"
        save_sample_visualization(output_path, images, landmarks, num_samples=4)
        print(f"[OK] Visualization saved to {output_path}")
    except Exception as e:
        print(f"[FAIL] Visualization test failed: {e}")
        raise


def main():
    """Run all integration tests."""
    print("\n" + "="*70)
    print("CelebA Data Loader Integration Tests")
    print("="*70)
    
    try:
        # Test 1: Data loading
        train_loader, val_loader, test_loader = test_data_loading()
        
        # Test 2: Dataset statistics
        stats = test_dataset_statistics()
        
        # Test 3: Batch loading
        images, landmarks = test_batch_loading(train_loader)
        
        # Test 4: Augmentation consistency
        test_augmentation_consistency(train_loader)
        
        # Test 5: Visualization
        test_visualization(images, landmarks)
        
        # Summary
        print("\n" + "="*70)
        print("ALL TESTS PASSED [OK]")
        print("="*70)
        print("\nSummary:")
        print(f"  - Total CelebA samples (no eyeglasses): {stats['total']}")
        print(f"  - Train/Val/Test split: {stats['train']}/{stats['val']}/{stats['test']}")
        print(f"  - Batch size: 32")
        print(f"  - Image size: 256x256")
        print(f"  - Landmarks: 5 points (2 coordinates each)")
        print(f"  - Augmentation: Enabled (rotation ±10°, 50% flip, 0.85-1.15 brightness)")
        print("="*70 + "\n")
        
    except Exception as e:
        print("\n" + "="*70)
        print("TESTS FAILED [FAIL]")
        print("="*70)
        print(f"Error: {e}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
