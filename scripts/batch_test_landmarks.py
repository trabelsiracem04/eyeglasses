#!/usr/bin/env python3
"""
Batch test script for facial landmark detection pipeline.
Tests multiple images and generates a detailed report.
"""

from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from app.pipeline import GlassesPipeline


def batch_test(num_images: int = 10) -> None:
    """
    Test landmark detection on multiple images and generate report.
    """
    
    print("\n" + "="*80)
    print("BATCH TEST: FACIAL LANDMARK DETECTION PIPELINE")
    print("="*80 + "\n")
    
    # Initialize pipeline once
    print("[*] Initializing pipeline...")
    checkpoint = Path("checkpoints/best_model.pth")
    if not checkpoint.exists():
        print(f"[ERROR] Model not found: {checkpoint}")
        return
    
    try:
        pipeline = GlassesPipeline(
            model_checkpoint=str(checkpoint),
            device="cpu"
        )
        print("[OK] Pipeline initialized\n")
    except Exception as e:
        print(f"[ERROR] Failed to initialize pipeline: {e}")
        return
    
    # Test on multiple images
    results = []
    celebA_dir = Path("data/celebA_dataset/img_align_celeba/img_align_celeba")
    
    print(f"[*] Testing on {num_images} CelebA images...\n")
    print("-" * 80)
    
    for i in range(1, num_images + 1):
        img_path = celebA_dir / f"{i:06d}.jpg"
        
        if not img_path.exists():
            break
        
        try:
            # Load image
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            
            # Detect landmarks
            landmarks = pipeline.run_v2(img_rgb)
            
            if landmarks is None:
                status = "FAILED (no face)"
                results.append({
                    "image": img_path.name,
                    "status": status,
                    "landmarks": None,
                })
                print(f"[{i:2d}] {img_path.name:15} ... {status}")
            else:
                # Calculate eye distance
                left_eye = landmarks[0]
                right_eye = landmarks[1]
                eye_distance = np.linalg.norm(np.array(right_eye) - np.array(left_eye))
                
                results.append({
                    "image": img_path.name,
                    "status": "OK",
                    "landmarks": landmarks,
                    "eye_distance": eye_distance,
                })
                print(f"[{i:2d}] {img_path.name:15} ... OK (eye_dist: {eye_distance:6.2f}px)")
        
        except Exception as e:
            results.append({
                "image": img_path.name,
                "status": f"ERROR: {str(e)[:40]}",
                "landmarks": None,
            })
            print(f"[{i:2d}] {img_path.name:15} ... ERROR")
    
    # Print summary
    print("-" * 80)
    print()
    
    successful = sum(1 for r in results if r["status"] == "OK")
    failed = len(results) - successful
    success_rate = (successful / len(results)) * 100 if results else 0
    
    print("="*80)
    print("TEST SUMMARY")
    print("="*80)
    print(f"Total images tested    : {len(results)}")
    print(f"Successful detections  : {successful}")
    print(f"Failed detections      : {failed}")
    print(f"Success rate           : {success_rate:.1f}%")
    print()
    
    if successful > 0:
        eye_distances = [r["eye_distance"] for r in results if "eye_distance" in r]
        print("Eye Distance Statistics:")
        print(f"  Min  : {min(eye_distances):.2f} pixels")
        print(f"  Max  : {max(eye_distances):.2f} pixels")
        print(f"  Mean : {np.mean(eye_distances):.2f} pixels")
        print(f"  Std  : {np.std(eye_distances):.2f} pixels")
        print()
    
    print("="*80)
    print()


def main():
    """Main entry point."""
    num_images = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    batch_test(num_images)


if __name__ == "__main__":
    main()
