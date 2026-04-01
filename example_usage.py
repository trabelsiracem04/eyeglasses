#!/usr/bin/env python3
"""
Quick guide: How to use the new run_v2() pipeline.

Example showing basic usage of the improved facial landmark detection.
"""

from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).parent))

from app.pipeline import GlassesPipeline


def main():
    """
    Simple example of using the GlassesPipeline.
    """
    
    print("\n" + "=" * 80)
    print("FACIAL LANDMARK DETECTION - QUICK START GUIDE")
    print("=" * 80 + "\n")
    
    # Step 1: Initialize the pipeline
    print("Step 1: Initialize the pipeline")
    print("-" * 80)
    
    checkpoint = Path("checkpoints/best_model.pth")
    if not checkpoint.exists():
        print(f"[FAIL] Model not found: {checkpoint}")
        return
    
    pipeline = GlassesPipeline(
        model_checkpoint=str(checkpoint),
        device="cpu",  # or "cuda" if you have GPU
    )
    print("[OK] Pipeline initialized\n")
    
    # Step 2: Load an image
    print("Step 2: Load an image")
    print("-" * 80)
    
    img_path = Path("data/celebA_dataset/img_align_celeba/img_align_celeba/000001.jpg")
    if not img_path.exists():
        print(f"[FAIL] Image not found: {img_path}")
        return
    
    img_bgr = cv2.imread(str(img_path))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    print(f"[OK] Loaded image: {img_rgb.shape[1]}x{img_rgb.shape[0]}\n")
    
    # Step 3: Run detection with run_v2() (RECOMMENDED)
    print("Step 3: Detect landmarks using run_v2() (RECOMMENDED)")
    print("-" * 80)
    
    landmarks = pipeline.run_v2(img_rgb)
    
    if landmarks is None:
        print("[FAIL] No face detected")
        return
    
    print("[OK] Detected 5 facial landmarks:")
    for i, (name, (x, y)) in enumerate(zip(pipeline.landmark_names, landmarks)):
        print(f"    {name:8} : ({x:7.1f}, {y:7.1f})")
    print()
    
    # Step 4: Visualize results
    print("Step 4: Visualize landmarks")
    print("-" * 80)
    
    output_path = Path("test_output/example_result.jpg")
    vis = pipeline.visualize(img_rgb, landmarks, output_path=output_path)
    
    print(f"[OK] Saved visualization: {output_path}\n")
    
    # Additional info
    print("=" * 80)
    print("ABOUT THE NEW run_v2() PIPELINE")
    print("=" * 80 + "\n")
    
    print("Key improvements over run():")
    print("  [1] Works on ANY image size (not just square)")
    print("  [2] Resizes to exact training size (178x218)")
    print("  [3] Gives model what it was trained on")
    print("  [4] Simpler, more robust coordinate mapping")
    print("  [5] Better landmark prediction accuracy\n")
    
     print("Pipeline workflow (run_v2):")
     print("  [1] Detect face using MTCNN")
     print("  [2] Expand bbox asymmetrically (25% top, 15% bottom, 12% sides)")
     print("  [3] Convert to square for consistency")
     print("  [4] Resize directly to 224x224 training size")
     print("  [5] Run ResNet18 landmark model")
     print("  [6] Map landmarks back to original image\n")
    
    print("Return value:")
    print("  - NumPy array of shape (5, 2)")
    print("  - Each row is (x, y) coordinate in original image")
    print("  - Returns None if no face detected")
    print("  - Landmarks are: [L-Eye, R-Eye, Nose, L-Mouth, R-Mouth]\n")
    
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
