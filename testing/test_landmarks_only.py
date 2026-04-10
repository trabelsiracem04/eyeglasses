#!/usr/bin/env python3
"""
Test Landmarks Model on any Photo

Takes any photo, resizes to 224x224, and runs landmark detection.
Outputs: landmarks coordinates and visualization image.

Usage:
    python testing/test_landmarks_only.py <path_to_photo>

Example:
    python testing/test_landmarks_only.py my_photo.jpg
"""

from pathlib import Path
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from landmarks.checkpoint_loader import load_best_model
from landmarks.celeba_data_loader import IMAGENET_MEAN, IMAGENET_STD
from utils.visualization import draw_landmarks_on_image


def test_landmarks_only(image_path: str) -> None:
    """
    Test landmark detection on any photo.
    
    Steps:
    1. Load image
    2. Resize to 224x224
    3. Run landmark detection
    4. Save visualization
    5. Output landmark coordinates
    """
    
    print("\n" + "="*80)
    print("LANDMARKS MODEL TEST")
    print("="*80 + "\n")
    
    # Validate image
    image_path = Path(image_path)
    if not image_path.exists():
        print(f"[ERROR] Image not found: {image_path}")
        return
    
    print(f"[INFO] Loading image: {image_path}")
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"[ERROR] Failed to load image")
        return
    
    original_image = image.copy()
    print(f"[INFO] Original image size: {image.shape[1]}x{image.shape[0]}")
    
    # Load model
    print("\n[STEP 1] Loading landmark model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_best_model(device=device, num_landmarks=3)
    model.eval()
    print(f"[INFO] Model loaded on {device}")
    
    # Resize to 224x224
    input_size = 224
    image_resized = cv2.resize(image, (input_size, input_size))
    print(f"[INFO] Resized to: {input_size}x{input_size}")
    
    # Normalize with ImageNet normalization
    image_tensor = torch.from_numpy(image_resized).permute(2, 0, 1).float() / 255.0
    imagenet_mean = torch.from_numpy(IMAGENET_MEAN).view(3, 1, 1)
    imagenet_std = torch.from_numpy(IMAGENET_STD).view(3, 1, 1)
    image_tensor = (image_tensor - imagenet_mean) / imagenet_std
    image_tensor = image_tensor.unsqueeze(0).to(device)
    
    # Run inference
    print("\n[STEP 2] Detecting landmarks...")
    with torch.no_grad():
        output = model(image_tensor)
    
    # Extract landmark coordinates
    output_np = output[0].cpu().numpy()
    landmarks_normalized = output_np.reshape(3, 2)
    print(f"[INFO] Landmarks detected (normalized 0-1): {landmarks_normalized}")
    
    # Map to resized image coordinates
    landmarks_resized = landmarks_normalized * np.array([input_size, input_size])
    print(f"[INFO] Landmarks in 224x224 image: {landmarks_resized}")
    
    # Scale back to original image size
    scale_x = original_image.shape[1] / input_size
    scale_y = original_image.shape[0] / input_size
    landmarks_original = landmarks_resized * np.array([scale_x, scale_y])
    print(f"[INFO] Landmarks in original image: {landmarks_original}")
    
    # Visualize
    print("\n[STEP 3] Creating visualization...")
    vis_image = draw_landmarks_on_image(
        original_image.copy(),
        landmarks_original,
        color=(0, 255, 0),
        radius=5
    )
    
    # Save
    output_path = Path("testing_output") / f"{image_path.stem}_landmarks_only.jpg"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), vis_image)
    print(f"[SUCCESS] Visualization saved: {output_path}")
    
    # Output summary
    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    print(f"Image: {image_path}")
    print(f"Original size: {original_image.shape[1]}x{original_image.shape[0]}")
    print(f"\nLandmarks (pixel coordinates in original image):")
    landmark_names = ["Left Eye", "Right Eye", "Nose"]
    for i, (name, coord) in enumerate(zip(landmark_names, landmarks_original)):
        print(f"  {i+1}. {name}: x={coord[0]:.1f}, y={coord[1]:.1f}")
    
    # Compute eye distance
    eye_distance = np.linalg.norm(landmarks_original[0] - landmarks_original[1])
    print(f"\nEye distance (pixels): {eye_distance:.2f}")
    print(f"Output image: {output_path}")
    print("="*80 + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python testing/test_landmarks_only.py <path_to_photo>")
        print("Example: python testing/test_landmarks_only.py my_photo.jpg")
        sys.exit(1)
    
    test_landmarks_only(sys.argv[1])
