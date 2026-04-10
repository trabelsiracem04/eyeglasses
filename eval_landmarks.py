#!/usr/bin/env python3
"""
Test landmarks model on multiple CelebA images and report statistics.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

import cv2
import numpy as np
from app.pipeline import GlassesPipeline

# Test on more CelebA images
print("="*80)
print("COMPREHENSIVE LANDMARKS MODEL EVALUATION")
print("="*80)

pipeline = GlassesPipeline(model_checkpoint="checkpoints/best_model.pth", device="cpu")
print("[OK] Pipeline initialized\n")

celebA_dir = Path("data/celebA_dataset/img_align_celeba/img_align_celeba")
num_images = 50

print(f"Testing on {num_images} CelebA images...\n")

landmarks_list = []
eye_distances = []
success_count = 0
fail_reasons = {"no_face": 0, "load_error": 0}

for i in range(1, num_images + 1):
    img_path = celebA_dir / f"{i:06d}.jpg"
    
    if not img_path.exists():
        break
    
    try:
        # Load image
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            fail_reasons["load_error"] += 1
            continue
        
        # Run inference
        landmarks = pipeline.run_v2(img_bgr)
        
        if landmarks is not None:
            landmarks_list.append(landmarks)
            eye_dist = np.linalg.norm(landmarks[0] - landmarks[1])
            eye_distances.append(eye_dist)
            success_count += 1
        else:
            fail_reasons["no_face"] += 1
    except Exception as e:
        fail_reasons["load_error"] += 1

# Compute statistics
if landmarks_list:
    landmarks_array = np.array(landmarks_list)  # [N, 3, 2]
    
    print("DETECTION RESULTS")
    print("-" * 80)
    print(f"Successfully detected: {success_count}/{num_images} ({100*success_count/num_images:.1f}%)")
    print(f"Detection failures: {num_images - success_count}")
    print(f"  - No face detected: {fail_reasons['no_face']}")
    print(f"  - Load errors: {fail_reasons['load_error']}")
    
    print("\nEYE DISTANCE STATISTICS (pixels)")
    print("-" * 80)
    eye_distances = np.array(eye_distances)
    print(f"Mean: {np.mean(eye_distances):.2f}px")
    print(f"Std Dev: {np.std(eye_distances):.2f}px")
    print(f"Min: {np.min(eye_distances):.2f}px")
    print(f"Max: {np.max(eye_distances):.2f}px")
    
    print("\nLANDMARK POSITION STATISTICS")
    print("-" * 80)
    landmark_names = ["Left Eye", "Right Eye", "Nose"]
    for idx, name in enumerate(landmark_names):
        coords = landmarks_array[:, idx, :]  # [N, 2]
        print(f"{name}:")
        print(f"  X - Mean: {np.mean(coords[:, 0]):.1f}px, Std: {np.std(coords[:, 0]):.1f}px")
        print(f"  Y - Mean: {np.mean(coords[:, 1]):.1f}px, Std: {np.std(coords[:, 1]):.1f}px")

print("="*80)
