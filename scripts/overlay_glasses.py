#!/usr/bin/env python3
"""
Quick Script to Overlay Glasses on a Photo

Usage:
    python overlay_glasses.py <image_path> <glasses_style>

Example:
    python overlay_glasses.py bouja.jpg aviator
    python overlay_glasses.py photo.jpg round
    python overlay_glasses.py face.jpg sport

Available styles: aviator, round, square, sport, thin_frame
"""

import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))

from glasses.overlay import GlassesOverlay
from app.pipeline import GlassesPipeline


def main():
    # Parse command line arguments
    if len(sys.argv) < 2:
        print("Usage: python overlay_glasses.py <image_path> [glasses_style]")
        print("\nAvailable styles: aviator, round, square, sport, thin_frame")
        print("\nExample:")
        print("  python overlay_glasses.py bouja.jpg aviator")
        sys.exit(1)
    
    image_path = sys.argv[1]
    glasses_style = sys.argv[2] if len(sys.argv) > 2 else "aviator"
    
    # Validate image exists
    if not Path(image_path).exists():
        print(f"[ERROR] Image not found: {image_path}")
        sys.exit(1)
    
    print("\n" + "="*80)
    print(f"GLASSES OVERLAY: {glasses_style}")
    print("="*80 + "\n")
    
    # Load image
    print(f"[*] Loading image: {image_path}")
    face_bgr = cv2.imread(image_path)
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    print(f"[OK] Image loaded: {face_rgb.shape}")
    
    # Detect landmarks
    print(f"\n[*] Detecting facial landmarks...")
    checkpoint = Path("checkpoints/best_model.pth")
    
    if not checkpoint.exists():
        print(f"[ERROR] Model not found: {checkpoint}")
        sys.exit(1)
    
    try:
        pipeline = GlassesPipeline(model_checkpoint=str(checkpoint), device="cpu")
        landmarks = pipeline.run_v2(face_rgb)
        
        if landmarks is None:
            print("[ERROR] No face detected")
            sys.exit(1)
        
        left_eye = tuple(landmarks[0])
        right_eye = tuple(landmarks[1])
        
        print(f"[OK] Landmarks detected")
        print(f"    L-Eye: {left_eye}")
        print(f"    R-Eye: {right_eye}")
        
    except Exception as e:
        print(f"[ERROR] Landmark detection failed: {e}")
        sys.exit(1)
    
    # Overlay glasses
    print(f"\n[*] Overlaying {glasses_style} glasses...")
    try:
        overlay = GlassesOverlay()
        result_rgb = overlay.overlay(face_rgb, left_eye, right_eye, glasses_style)
        
        # Convert to BGR for saving
        result_bgr = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)
        
        # Save result
        output_path = f"{Path(image_path).stem}_with_{glasses_style}.jpg"
        cv2.imwrite(output_path, result_bgr)
        
        print(f"[OK] Glasses overlaid successfully")
        print(f"[OK] Saved to: {output_path}")
        
    except Exception as e:
        print(f"[ERROR] Overlay failed: {e}")
        sys.exit(1)
    
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()
