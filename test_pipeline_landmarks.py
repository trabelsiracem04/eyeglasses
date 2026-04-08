#!/usr/bin/env python3
"""
Test Facial Landmark Detection Pipeline with Face Detection

This script focuses ONLY on:
1. Face detection (using MTCNN)
2. Facial landmark detection (using trained model)
3. Coordinate mapping and visualization

Usage:
    python test_pipeline_landmarks.py [image_path]

Examples:
    python test_pipeline_landmarks.py data/celebA_dataset/img_align_celeba/img_align_celeba/000001.jpg
    python test_pipeline_landmarks.py data/celebA_dataset/img_align_celeba/img_align_celeba/000002.jpg
"""

from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from app.pipeline import GlassesPipeline


def test_landmark_detection(image_path: str) -> None:
    """
    Test the landmark detection pipeline on a single image.
    
    Steps:
    1. Load image
    2. Detect face
    3. Detect 5 facial landmarks
    4. Visualize landmarks on image
    5. Save result
    """
    
    print("\n" + "="*80)
    print("FACIAL LANDMARK DETECTION PIPELINE TEST")
    print("="*80 + "\n")
    
    # Validate image exists
    image_path = Path(image_path)
    if not image_path.exists():
        print(f"[ERROR] Image not found: {image_path}")
        return
    
    # Step 1: Load image
    print(f"[*] Loading image: {image_path}")
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        print(f"[ERROR] Failed to load image")
        return
    
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    print(f"[OK] Image loaded: {w}x{h} pixels\n")
    
    # Step 2: Initialize pipeline
    print("[*] Initializing pipeline...")
    checkpoint = Path("checkpoints/best_model.pth")
    if not checkpoint.exists():
        print(f"[ERROR] Model not found: {checkpoint}")
        return
    
    try:
        pipeline = GlassesPipeline(
            model_checkpoint=str(checkpoint),
            device="cpu"  # Use CPU for compatibility
        )
        print("[OK] Pipeline initialized\n")
    except Exception as e:
        print(f"[ERROR] Failed to initialize pipeline: {e}")
        return
    
    # Step 3: Detect face and landmarks
    print("[*] Detecting face and landmarks...")
    try:
        landmarks = pipeline.run_v2(img_rgb)
        
        if landmarks is None:
            print("[ERROR] No face detected in image")
            return
        
        print("[OK] Face detected and landmarks extracted\n")
        
    except Exception as e:
        print(f"[ERROR] Detection failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Step 4: Display landmarks
    print("Detected Landmarks (pixel coordinates):")
    print("-" * 80)
    landmark_names = ["L-Eye", "R-Eye", "Nose", "L-Mouth", "R-Mouth"]
    for i, (name, (x, y)) in enumerate(zip(landmark_names, landmarks)):
        print(f"  {i+1}. {name:10} : x={x:7.2f}, y={y:7.2f}")
    print()
    
    # Step 5: Calculate eye distance (useful for glasses overlay)
    left_eye = landmarks[0]
    right_eye = landmarks[1]
    eye_distance = np.linalg.norm(np.array(right_eye) - np.array(left_eye))
    eye_center = (np.array(left_eye) + np.array(right_eye)) / 2
    
    print("Eye Metrics:")
    print("-" * 80)
    print(f"  Eye distance    : {eye_distance:.2f} pixels")
    print(f"  Eye center      : ({eye_center[0]:.2f}, {eye_center[1]:.2f})")
    print()
    
    # Step 6: Visualize landmarks on image
    print("[*] Creating visualization...")
    vis_rgb = img_rgb.copy()
    
    # Draw landmarks as circles
    landmark_colors = [
        (255, 0, 0),      # L-Eye: Red
        (0, 255, 0),      # R-Eye: Green
        (0, 0, 255),      # Nose: Blue
        (255, 165, 0),    # L-Mouth: Orange
        (255, 0, 255),    # R-Mouth: Magenta
    ]
    
    for (x, y), color, name in zip(landmarks, landmark_colors, landmark_names):
        # Draw circle at landmark
        cv2.circle(vis_rgb, (int(x), int(y)), radius=5, color=color, thickness=-1)
        # Draw label
        cv2.putText(
            vis_rgb, 
            name, 
            (int(x) + 10, int(y) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )
    
    # Draw line between eyes
    cv2.line(
        vis_rgb,
        (int(left_eye[0]), int(left_eye[1])),
        (int(right_eye[0]), int(right_eye[1])),
        (0, 255, 0),
        2
    )
    
    # Save visualization
    output_path = Path("test_output") / f"{image_path.stem}_landmarks.jpg"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    vis_bgr = cv2.cvtColor(vis_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), vis_bgr)
    
    print(f"[OK] Visualization saved: {output_path}\n")
    
    # Summary
    print("="*80)
    print("TEST COMPLETE")
    print("="*80)
    print(f"\nImage      : {image_path}")
    print(f"Resolution : {w}x{h}")
    print(f"Output     : {output_path}")
    print(f"Landmarks  : 5 detected successfully")
    print()


def main():
    """Main entry point."""
    
    # Determine which image to test
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        # Default to first CelebA image
        image_path = "data/celebA_dataset/img_align_celeba/img_align_celeba/000001.jpg"
    
    test_landmark_detection(image_path)


if __name__ == "__main__":
    main()
