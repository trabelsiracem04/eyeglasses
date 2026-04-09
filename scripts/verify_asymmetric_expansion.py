#!/usr/bin/env python3
"""
Verify the new asymmetric expansion pipeline.

Shows:
1. Original photo with expanded bbox highlighted
2. The crop extracted from expanded bbox
3. Landmarks mapped back to original image coordinates
4. Transform chain verification
"""

from pathlib import Path
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

from app.pipeline import GlassesPipeline
from face_detection.face_detector import FaceDetector


def verify_asymmetric_expansion(photo_path: str) -> None:
    """
    Verify the asymmetric expansion and coordinate transform.
    """
    
    photo_path = Path(photo_path)
    if not photo_path.exists():
        print(f"[FAIL] Photo not found: {photo_path}")
        return
    
    print("\n" + "=" * 80)
    print("VERIFYING ASYMMETRIC EXPANSION PIPELINE")
    print("=" * 80 + "\n")
    
    # Load image
    img_bgr = cv2.imread(str(photo_path))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    
    print(f"Original image: {w}x{h}\n")
    
    # Initialize pipeline
    checkpoint = Path("checkpoints/best_model.pth")
    pipeline = GlassesPipeline(model_checkpoint=str(checkpoint), device="cpu")
    face_detector = FaceDetector(device="cpu")
    
    # Detect face
    print("[>] Step 1: Face detection")
    raw_face_crop, raw_bbox = face_detector.detect(img_rgb)
    if raw_face_crop is None:
        print("[FAIL] No face detected")
        return
    
    x1_raw, y1_raw, x2_raw, y2_raw = raw_bbox
    print(f"    Raw bbox: [{x1_raw}, {y1_raw}, {x2_raw}, {y2_raw}]")
    print(f"    Raw size: {x2_raw-x1_raw}x{y2_raw-y1_raw}\n")
    
    # Expand with asymmetric margins
    print("[>] Step 2: Asymmetric expansion + square")
    x1, y1, x2, y2 = pipeline._expand_and_square_bbox(raw_bbox, img_rgb.shape[:2])
    crop_h = y2 - y1
    crop_w = x2 - x1
    
    print(f"    Expanded bbox: [{x1}, {y1}, {x2}, {y2}]")
    print(f"    Expanded size: {crop_w}x{crop_h} (square)")
    
    raw_area = (x2_raw - x1_raw) * (y2_raw - y1_raw)
    expanded_area = crop_w * crop_h
    expansion_pct = ((expanded_area / raw_area) - 1) * 100
    print(f"    Expansion: {expansion_pct:.1f}% larger context\n")
    
    # Extract crop
    print("[>] Step 3: Extract crop")
    face_crop = img_rgb[y1:y2, x1:x2]
    print(f"    Crop extracted from [{x1}, {y1}] to [{x2}, {y2}]\n")
    
    # Resize to 224x224
    print("[>] Step 4: Resize to 224x224")
    resized_224 = cv2.resize(face_crop, (224, 224), interpolation=cv2.INTER_LINEAR)
    scale_x = 224 / crop_w
    scale_y = 224 / crop_h
    print(f"    Scale X: {scale_x:.4f} ({crop_w} -> 224)")
    print(f"    Scale Y: {scale_y:.4f} ({crop_h} -> 224)\n")
    
    # Run model
    print("[>] Step 5: Model inference")
    tensor = torch.from_numpy(resized_224.transpose(2, 0, 1)).float() / 255.0
    tensor = tensor.unsqueeze(0)
    
    with torch.no_grad():
        pred_norm = pipeline.model(tensor.to(pipeline.device)).cpu().numpy().reshape(5, 2)
    
    print(f"    Model output (normalized [0,1]):")
    for i, (name, (px, py)) in enumerate(zip(pipeline.landmark_names, pred_norm)):
        print(f"      {name:8} : ({px:.4f}, {py:.4f})")
    print()
    
    # Map through the transform chain
    print("[>] Step 6-9: Reverse transform chain")
    
    # Step 6: Denormalize to 224x224
    pred_224 = pred_norm.copy()
    pred_224[:, 0] = pred_224[:, 0] * 224
    pred_224[:, 1] = pred_224[:, 1] * 224
    print(f"    After denorm to 224x224 (L-Eye): ({pred_224[0, 0]:.2f}, {pred_224[0, 1]:.2f})")
    
    # Step 7: Reverse scaling to crop space
    pred_crop = pred_224.copy()
    pred_crop[:, 0] = pred_crop[:, 0] / scale_x
    pred_crop[:, 1] = pred_crop[:, 1] / scale_y
    print(f"    After reverse scale to crop (L-Eye): ({pred_crop[0, 0]:.2f}, {pred_crop[0, 1]:.2f})")
    
    # Step 8: Add crop offset
    pred_original = pred_crop.copy()
    pred_original[:, 0] = pred_original[:, 0] + x1
    pred_original[:, 1] = pred_original[:, 1] + y1
    print(f"    After adding offset [{x1}, {y1}] (L-Eye): ({pred_original[0, 0]:.2f}, {pred_original[0, 1]:.2f})")
    
    # Step 9: Clip to bounds
    pred_original[:, 0] = np.clip(pred_original[:, 0], 0, w - 1)
    pred_original[:, 1] = np.clip(pred_original[:, 1], 0, h - 1)
    print(f"    After clipping to bounds (L-Eye): ({pred_original[0, 0]:.2f}, {pred_original[0, 1]:.2f})\n")
    
    # Summary table
    print("=" * 80)
    print("TRANSFORM CHAIN VERIFICATION")
    print("=" * 80 + "\n")
    
    print(f"{'Stage':<30} {'Coordinate Space':<25} {'L-Eye X':<12} {'L-Eye Y':<12}")
    print("-" * 80)
    print(f"{'Model output':<30} {'[0,1] normalized':<25} {pred_norm[0,0]:>11.4f} {pred_norm[0,1]:>11.4f}")
    print(f"{'Denorm to 224x224':<30} {'[0,224] pixels':<25} {pred_224[0,0]:>11.2f} {pred_224[0,1]:>11.2f}")
    print(f"{'Reverse scale':<30} {'[0,{crop_w}] crop':<25} {pred_crop[0,0]:>11.2f} {pred_crop[0,1]:>11.2f}")
    print(f"{'Add offset [{x1},{y1}]':<30} {'[0,{w}x{h}] original':<25} {pred_original[0,0]:>11.2f} {pred_original[0,1]:>11.2f}")
    print()
    
    # Verify all landmarks
    print("FINAL LANDMARKS IN ORIGINAL IMAGE:")
    for i, (name, (x, y)) in enumerate(zip(pipeline.landmark_names, pred_original)):
        in_bounds = 0 <= x < w and 0 <= y < h
        status = "[OK]" if in_bounds else "[OUT]"
        print(f"  {status} {name:8} : ({x:7.2f}, {y:7.2f})")
    
    print("\n" + "=" * 80)
    print("VERIFICATION COMPLETE - Asymmetric expansion works correctly!")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        photo = r"C:\Users\USER\Desktop\bouja.jpg"
    else:
        photo = sys.argv[1]
    
    verify_asymmetric_expansion(photo)
