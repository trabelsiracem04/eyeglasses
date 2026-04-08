#!/usr/bin/env python3
"""
Glasses Overlay Integration Test and Demo

This script demonstrates how to integrate the glasses overlay system
with the landmark detection pipeline. It:

1. Loads a face image
2. Detects facial landmarks (eyes)
3. Overlays different glasses styles
4. Saves results with visualization
"""

from pathlib import Path
import sys

import cv2
import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from glasses.overlay import GlassesOverlay
from app.pipeline import GlassesPipeline


def test_overlay_on_photo(image_path: str) -> None:
    """
    Test glasses overlay on a photo by:
    1. Loading the image
    2. Detecting eye landmarks
    3. Overlaying glasses
    4. Saving results
    
    Args:
        image_path (str): Path to the test image
    """
    print("\n" + "="*80)
    print("GLASSES OVERLAY TEST")
    print("="*80 + "\n")
    
    # Validate image exists
    image_path = Path(image_path)
    if not image_path.exists():
        print(f"[ERROR] Image not found: {image_path}")
        return
    
    print(f"[INFO] Loading image: {image_path}")
    
    # Load image in BGR format (OpenCV standard)
    face_bgr = cv2.imread(str(image_path))
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    
    print(f"[SUCCESS] Image loaded: {face_rgb.shape}")
    
    # Initialize landmark detection pipeline
    print(f"\n[INFO] Initializing landmark detection pipeline...")
    try:
        checkpoint = Path("checkpoints/best_model.pth")
        if not checkpoint.exists():
            print(f"[ERROR] Model checkpoint not found: {checkpoint}")
            return
        
        pipeline = GlassesPipeline(model_checkpoint=str(checkpoint), device="cpu")
        print("[SUCCESS] Pipeline initialized")
    except Exception as e:
        print(f"[ERROR] Failed to initialize pipeline: {e}")
        return
    
    # Detect facial landmarks
    print(f"\n[INFO] Detecting facial landmarks...")
    try:
        landmarks = pipeline.run_v2(face_rgb)
        
        if landmarks is None:
            print("[ERROR] No face detected in image")
            return
        
        print(f"[SUCCESS] Detected {len(landmarks)} landmarks")
        
        # Extract eye coordinates (landmarks[0] = L-Eye, landmarks[1] = R-Eye)
        left_eye = tuple(landmarks[0])
        right_eye = tuple(landmarks[1])
        
        print(f"  L-Eye: {left_eye}")
        print(f"  R-Eye: {right_eye}")
        print(f"  Nose: {landmarks[2]}")
        print(f"  L-Mouth: {landmarks[3]}")
        print(f"  R-Mouth: {landmarks[4]}")
        
    except Exception as e:
        print(f"[ERROR] Failed to detect landmarks: {e}")
        return
    
    # Initialize glasses overlay system
    print(f"\n[INFO] Initializing glasses overlay system...")
    try:
        overlay_system = GlassesOverlay()
        print("[SUCCESS] Glasses overlay system initialized")
    except Exception as e:
        print(f"[ERROR] Failed to initialize overlay system: {e}")
        return
    
    # Test each glasses style
    print(f"\n[INFO] Testing glasses overlay with different styles...\n")
    
    # Get all available glasses styles
    glasses_styles = list(overlay_system.glasses_metadata.keys())
    
    # Create output directory
    output_dir = Path("test_output/glasses_overlay")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for glasses_style in glasses_styles:
        try:
            print(f"[INFO] Overlaying {glasses_style}...")
            
            # Overlay glasses
            result_rgb = overlay_system.overlay(
                face_rgb,
                left_eye,
                right_eye,
                glasses_style
            )
            
            # Convert back to BGR for saving (OpenCV uses BGR)
            result_bgr = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)
            
            # Save result
            output_path = output_dir / f"face_with_{glasses_style}.jpg"
            cv2.imwrite(str(output_path), result_bgr)
            
            print(f"[SUCCESS] Saved to: {output_path}\n")
            
        except Exception as e:
            print(f"[ERROR] Failed to overlay {glasses_style}: {e}\n")
    
    # Create a comparison image with all glasses styles
    print(f"[INFO] Creating comparison image with all styles...")
    try:
        create_comparison_image(
            face_rgb,
            left_eye,
            right_eye,
            overlay_system,
            output_dir
        )
        print("[SUCCESS] Comparison image created\n")
    except Exception as e:
        print(f"[WARNING] Failed to create comparison: {e}\n")
    
    print("="*80)
    print("TEST COMPLETE")
    print("="*80 + "\n")


def create_comparison_image(face_rgb: np.ndarray,
                           left_eye: tuple,
                           right_eye: tuple,
                           overlay_system: GlassesOverlay,
                           output_dir: Path) -> None:
    """
    Create a single image showing all glasses styles side-by-side.
    
    Args:
        face_rgb (np.ndarray): Face image in RGB format
        left_eye (tuple): Left eye coordinates
        right_eye (tuple): Right eye coordinates
        overlay_system (GlassesOverlay): Initialized overlay system
        output_dir (Path): Directory to save comparison image
    """
    glasses_styles = list(overlay_system.glasses_metadata.keys())
    
    # Resize all images to same height for comparison
    target_height = 300
    aspect_ratio = face_rgb.shape[1] / face_rgb.shape[0]
    target_width = int(target_height * aspect_ratio)
    
    # Create small versions for comparison
    small_face = cv2.resize(face_rgb, (target_width, target_height))
    
    # Scale eye coordinates for small image
    scale_y = target_height / face_rgb.shape[0]
    scale_x = target_width / face_rgb.shape[1]
    
    small_left_eye = (left_eye[0] * scale_x, left_eye[1] * scale_y)
    small_right_eye = (right_eye[0] * scale_x, right_eye[1] * scale_y)
    
    # Create comparison grid
    num_cols = 3
    num_rows = (len(glasses_styles) + num_cols - 1) // num_cols
    
    # Keep a 20px left/right outer margin and 20px gaps between columns.
    grid_width = num_cols * target_width + 20 * (num_cols + 1)
    grid_height = target_height * num_rows + 40 * (num_rows - 1)
    
    # Create blank canvas
    comparison = np.ones(
        (grid_height + 60, grid_width, 3),
        dtype=np.uint8
    ) * 255
    
    # Add title
    cv2.putText(
        comparison,
        "Glasses Overlay Comparison",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 0, 0),
        2
    )
    
    # Fill grid with glasses overlays
    for idx, glasses_style in enumerate(glasses_styles):
        row = idx // num_cols
        col = idx % num_cols
        
        y_pos = 60 + row * (target_height + 40)
        x_pos = 20 + col * (target_width + 20)
        
        try:
            # Create overlay
            overlay_result = overlay_system.overlay(
                small_face,
                small_left_eye,
                small_right_eye,
                glasses_style
            )
        except Exception as e:
            print(f"[WARNING] Skipping {glasses_style} in comparison: {e}")
            overlay_result = small_face.copy()
        
        # Place on grid
        comparison[y_pos:y_pos+target_height, x_pos:x_pos+target_width] = overlay_result
        
        # Add label
        cv2.putText(
            comparison,
            glasses_style,
            (x_pos + 10, y_pos + target_height + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            1
        )
    
    # Convert RGB to BGR for saving
    comparison_bgr = cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR)
    
    # Save comparison
    output_path = output_dir / "comparison_all_styles.jpg"
    cv2.imwrite(str(output_path), comparison_bgr)
    
    print(f"[SUCCESS] Comparison image saved: {output_path}")


if __name__ == "__main__":
    """
    Main entry point for testing glasses overlay.
    
    Usage:
        python test_glasses_overlay.py [image_path]
    
    If no image path provided, uses default bouja.jpg
    """
    
    # Get image path from command line or use default
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        # Default to bouja.jpg for testing
        image_path = r"C:\Users\USER\Desktop\bouja.jpg"
    
    # Run test
    test_overlay_on_photo(image_path)
