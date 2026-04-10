#!/usr/bin/env python3
"""
Test Full Pipeline (Face Detection + Landmarks + Glasses Overlay) on User Photo

Complete pipeline: detects face, finds landmarks, overlays glasses.
Outputs: glasses-overlaid image with all available glasses styles.

Usage:
    python testing/test_glasses_on_photo.py <path_to_photo>

Example:
    python testing/test_glasses_on_photo.py my_photo.jpg
"""

from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.pipeline import GlassesPipeline
from glasses.overlay import GlassesOverlay


def test_full_pipeline(image_path: str) -> None:
    """
    Test full pipeline: face detection + landmarks + glasses overlay.
    
    Steps:
    1. Load image
    2. Detect face
    3. Detect landmarks
    4. Apply glasses overlay for all styles
    5. Save results (individual and grid)
    """
    
    print("\n" + "="*80)
    print("FULL PIPELINE TEST (Face + Landmarks + Glasses Overlay)")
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
    
    # Initialize pipeline and overlay
    print("\n[STEP 1] Initializing pipeline and overlay...")
    pipeline = GlassesPipeline(model_checkpoint="checkpoints/best_model.pth")
    overlay = GlassesOverlay()
    print("[INFO] Pipeline ready")
    
    # Detect face and landmarks using run_v2 (NEW pipeline)
    print("\n[STEP 2] Detecting face and landmarks...")
    landmarks = pipeline.run_v2(image)
    
    if landmarks is None:
        print("[ERROR] No face detected in image")
        return
    
    print(f"[INFO] Landmarks detected")
    
    # Get available glasses styles
    print("\n[STEP 3] Loading glasses metadata...")
    glasses_metadata = overlay.glasses_metadata
    if not glasses_metadata:
        print("[ERROR] No glasses styles available")
        return
    
    print(f"[INFO] {len(glasses_metadata)} glasses styles found:")
    for i, (style_name, style_data) in enumerate(glasses_metadata.items(), 1):
        print(f"  {i}. {style_name}")
    
    # Apply glasses for each style
    print("\n[STEP 4] Applying glasses overlays...")
    results = {}
    output_dir = Path("testing_output")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for style_name in glasses_metadata.keys():
        print(f"  - Applying {style_name}...")
        # Extract eye coordinates
        left_eye = tuple(landmarks[0])  # [x, y]
        right_eye = tuple(landmarks[1])  # [x, y]
        
        result_image = overlay.overlay(
            image.copy(),
            left_eye=left_eye,
            right_eye=right_eye,
            glasses_id=style_name
        )
        results[style_name] = result_image
        
        # Save individual result
        output_path = output_dir / f"{image_path.stem}_glasses_{style_name}.jpg"
        cv2.imwrite(str(output_path), result_image)
        print(f"    Saved: {output_path}")
    
    print(f"\n[INFO] Applied {len(results)} glasses styles")
    
    # Create grid visualization (if multiple styles)
    if len(results) > 1:
        print("\n[STEP 5] Creating grid visualization...")
        images_list = list(results.values())
        
        # Resize all images to same size for grid
        target_size = (300, 300)
        resized_images = [cv2.resize(img, target_size) for img in images_list]
        
        # Create grid - arrange in 2 columns
        rows = []
        for i in range(0, len(resized_images), 2):
            if i + 1 < len(resized_images):
                row = np.hstack([resized_images[i], resized_images[i+1]])
            else:
                # Single image in last row - pad with blank
                row = np.hstack([resized_images[i], np.ones_like(resized_images[i]) * 255])
            rows.append(row)
        
        # Stack rows vertically
        grid = np.vstack(rows)
        
        # Save grid
        grid_path = output_dir / f"{image_path.stem}_glasses_grid.jpg"
        cv2.imwrite(str(grid_path), grid)
        print(f"[SUCCESS] Grid saved: {grid_path}")
    
    # Output summary
    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    print(f"Image: {image_path}")
    print(f"Face detected: Yes")
    print(f"Landmarks detected: Yes (3 landmarks)")
    print(f"\nGlasses applied:")
    for i, style_name in enumerate(results.keys(), 1):
        output_name = f"{image_path.stem}_glasses_{style_name}.jpg"
        print(f"  {i}. {style_name}: {output_name}")
    
    if len(results) > 1:
        grid_name = f"{image_path.stem}_glasses_grid.jpg"
        print(f"\nGrid visualization: {grid_name}")
    
    print(f"\nOutput directory: {output_dir}")
    print("="*80 + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python testing/test_glasses_on_photo.py <path_to_photo>")
        print("Example: python testing/test_glasses_on_photo.py my_photo.jpg")
        sys.exit(1)
    
    test_full_pipeline(sys.argv[1])
