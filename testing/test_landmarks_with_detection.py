#!/usr/bin/env python3
"""
Test Landmarks Pipeline (Face Detection + Landmarks) on User Photo

Combines face detection and landmark detection.
Outputs: landmarks visualization image and coordinates.

Usage:
    python testing/test_landmarks_with_detection.py <path_to_photo>

Example:
    python testing/test_landmarks_with_detection.py my_photo.jpg
"""

from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.pipeline import GlassesPipeline


def test_landmarks_with_detection(image_path: str) -> None:
    """
    Test face detection + landmark detection pipeline on user photo.
    
    Steps:
    1. Load image
    2. Detect face
    3. Detect landmarks
    4. Visualize landmarks
    5. Save result
    """
    
    print("\n" + "="*80)
    print("LANDMARKS PIPELINE TEST (Face Detection + Landmarks)")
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
    
    print(f"[INFO] Image size: {image.shape[1]}x{image.shape[0]}")
    
    # Initialize pipeline
    print("\n[STEP 1] Initializing pipeline...")
    pipeline = GlassesPipeline()
    print("[INFO] Pipeline ready")
    
    # Detect face and landmarks
    print("\n[STEP 2] Detecting face...")
    face_detected = pipeline.face_detector.detect(image)
    if not face_detected:
        print("[ERROR] No face detected in image")
        return
    
    print(f"[INFO] Face detected: {len(face_detected)} face(s) found")
    
    print("\n[STEP 3] Detecting landmarks...")
    result = pipeline.detect_landmarks(image)
    
    if result is None or result.get("landmarks") is None:
        print("[ERROR] Failed to detect landmarks")
        return
    
    landmarks = result["landmarks"]
    print(f"[INFO] Landmarks detected: {landmarks.shape}")
    
    # Visualize
    print("\n[STEP 4] Creating visualization...")
    vis_image = result.get("visualization", image.copy())
    
    # Save
    output_path = Path("testing_output") / f"{image_path.stem}_landmarks_detection.jpg"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), vis_image)
    print(f"[SUCCESS] Visualization saved: {output_path}")
    
    # Output summary
    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    print(f"Image: {image_path}")
    print(f"Face detected: Yes")
    print(f"\nLandmarks (pixel coordinates):")
    landmark_names = ["Left Eye", "Right Eye", "Nose"]
    for i, (name, coord) in enumerate(zip(landmark_names, landmarks)):
        print(f"  {i+1}. {name}: x={coord[0]:.1f}, y={coord[1]:.1f}")
    
    # Compute eye distance
    eye_distance = np.linalg.norm(landmarks[0] - landmarks[1])
    print(f"\nEye distance (pixels): {eye_distance:.2f}")
    print(f"Output image: {output_path}")
    print("="*80 + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python testing/test_landmarks_with_detection.py <path_to_photo>")
        print("Example: python testing/test_landmarks_with_detection.py my_photo.jpg")
        sys.exit(1)
    
    test_landmarks_with_detection(sys.argv[1])
