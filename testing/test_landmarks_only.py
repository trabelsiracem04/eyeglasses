#!/usr/bin/env python3
"""
Test Landmarks Model ALONE on User Photo

Detects face, crops it, then runs landmark detection on the cropped face.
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

from landmarks.model import create_model
from landmarks.checkpoint_loader import load_best_model
from face_detection.face_detector import FaceDetector
from utils.visualization import draw_landmarks_on_image


def test_landmarks_only(image_path: str) -> None:
    """
    Test landmark detection on cropped face from user photo.
    
    Steps:
    1. Load image
    2. Detect face and crop
    3. Run landmark detection on crop
    4. Map landmarks back to original image
    5. Save visualization
    6. Output landmark coordinates
    """
    
    print("\n" + "="*80)
    print("LANDMARKS MODEL TEST (No Face Detection in Pipeline)")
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
    print(f"[INFO] Image size: {image.shape[1]}x{image.shape[0]}")
    
    # Step 1: Detect face
    print("\n[STEP 1] Detecting face...")
    face_detector = FaceDetector()
    faces = face_detector.detect(image)
    
    if not faces:
        print("[ERROR] No face detected in image")
        return
    
    # Use first face
    bbox = faces[0]
    x1, y1, x2, y2 = bbox
    print(f"[INFO] Face detected at: ({x1}, {y1}, {x2}, {y2})")
    
    # Crop face
    face_crop = image[y1:y2, x1:x2]
    print(f"[INFO] Face crop size: {face_crop.shape[1]}x{face_crop.shape[0]}")
    
    # Step 2: Load model
    print("\n[STEP 2] Loading landmark model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_best_model(device=device, num_landmarks=3)
    model.eval()
    print(f"[INFO] Model loaded on {device}")
    
    # Step 3: Resize crop to model input size
    input_size = 224
    face_resized = cv2.resize(face_crop, (input_size, input_size))
    
    # Normalize
    face_tensor = torch.from_numpy(face_resized).permute(2, 0, 1).float() / 255.0
    face_tensor = face_tensor.unsqueeze(0).to(device)
    
    # Step 4: Run inference
    print("\n[STEP 3] Detecting landmarks on cropped face...")
    with torch.no_grad():
        heatmaps = model(face_tensor)
    
    # Extract landmark coordinates from heatmaps
    landmarks = []
    for i in range(3):
        heatmap = heatmaps[0, i].cpu().numpy()
        y_coord, x_coord = np.unravel_index(heatmap.argmax(), heatmap.shape)
        landmarks.append([x_coord, y_coord])
    
    landmarks = np.array(landmarks)
    print(f"[INFO] Landmarks detected (model output space): {landmarks}")
    
    # Map back to crop coordinates
    scale_x = face_crop.shape[1] / input_size
    scale_y = face_crop.shape[0] / input_size
    landmarks_crop = landmarks * np.array([[scale_x, scale_y]])
    print(f"[INFO] Landmarks in crop space: {landmarks_crop}")
    
    # Map to original image coordinates
    landmarks_original = landmarks_crop + np.array([[x1, y1]])
    print(f"[INFO] Landmarks in original image: {landmarks_original}")
    
    # Step 5: Visualize
    print("\n[STEP 4] Creating visualization...")
    vis_image = draw_landmarks_on_image(
        original_image.copy(),
        landmarks_original,
        landmark_names=["Left Eye", "Right Eye", "Nose"]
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
    print(f"Face detected: Yes (size: {face_crop.shape[1]}x{face_crop.shape[0]})")
    print(f"\nLandmarks (pixel coordinates):")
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
