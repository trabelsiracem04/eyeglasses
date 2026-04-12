#!/usr/bin/env python3
"""
Apply Glasses to Photo - Full Pipeline Wrapper

Takes a photo and glasses style name, runs the complete pipeline:
1. Face detection
2. Landmark detection (3 points: left eye, right eye, nose)
3. Glasses overlay
4. Returns result image + metadata

Usage:
    from utils.apply_glasses_to_photo import apply_glasses_to_photo
    
    result = apply_glasses_to_photo(
        image_path="photo.jpg",
        glasses_style="round",
        checkpoint_path="checkpoints/best_model.pth"
    )
    
    if result["success"]:
        result_image = result["image"]  # numpy array BGR
        landmarks = result["landmarks"]
        eye_distance = result["eye_distance"]
    else:
        print(result["message"])
"""

from pathlib import Path
from typing import Dict, Optional
import sys

import cv2
import numpy as np

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import directly from modules (avoid circular imports with web/backend/app.py)
import importlib.util
pipeline_path = project_root / "app" / "pipeline.py"
spec = importlib.util.spec_from_file_location("pipeline", pipeline_path)
pipeline_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline_module)
GlassesPipeline = pipeline_module.GlassesPipeline

overlay_path = project_root / "glasses" / "overlay.py"
spec = importlib.util.spec_from_file_location("overlay", overlay_path)
overlay_module = importlib.util.module_from_spec(spec)
sys.modules['overlay'] = overlay_module
spec.loader.exec_module(overlay_module)
GlassesOverlay = overlay_module.GlassesOverlay


def apply_glasses_to_photo(
    image_path: str,
    glasses_style: str,
    checkpoint_path: str = "checkpoints/best_model.pth"
) -> Dict:
    """
    Apply glasses to a photo using the full pipeline.
    
    Detects face, finds 3 facial landmarks (left eye, right eye, nose),
    and overlays the specified glasses style on the photo.
    
    Args:
        image_path: Path to input photo (jpg, png, etc.)
        glasses_style: Name of glasses style (e.g., "round", "square", "sport", etc.)
        checkpoint_path: Path to model checkpoint (default: "checkpoints/best_model.pth")
    
    Returns:
        Dictionary with keys:
        - success (bool): Whether operation succeeded
        - message (str): Success or error message
        - image (np.ndarray or None): Result image in BGR format (same size as input)
        - landmarks (list or None): Detected landmarks [[x1,y1], [x2,y2], [x3,y3]]
        - eye_distance (float or None): Distance between left and right eyes in pixels
    
    Examples:
        >>> result = apply_glasses_to_photo("photo.jpg", "round")
        >>> if result["success"]:
        ...     cv2.imwrite("result.jpg", result["image"])
    """
    
    # ========================================================================
    # STEP 1: Validate inputs
    # ========================================================================
    
    image_path = Path(image_path)
    if not image_path.exists():
        return {
            "success": False,
            "message": f"Image not found: {image_path}",
            "image": None,
            "landmarks": None,
            "eye_distance": None
        }
    
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        return {
            "success": False,
            "message": f"Model checkpoint not found: {checkpoint_path}",
            "image": None,
            "landmarks": None,
            "eye_distance": None
        }
    
    # ========================================================================
    # STEP 2: Load image
    # ========================================================================
    
    try:
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            return {
                "success": False,
                "message": f"Failed to load image: {image_path}",
                "image": None,
                "landmarks": None,
                "eye_distance": None
            }
    except Exception as e:
        return {
            "success": False,
            "message": f"Error loading image: {str(e)}",
            "image": None,
            "landmarks": None,
            "eye_distance": None
        }
    
    # ========================================================================
    # STEP 3: Initialize pipeline and detect landmarks
    # ========================================================================
    
    try:
        pipeline = GlassesPipeline(model_checkpoint=str(checkpoint_path))
        
        # Run full pipeline: face detection + landmark detection
        landmarks = pipeline.run_v2(image_bgr)
        
        # No face detected
        if landmarks is None:
            return {
                "success": False,
                "message": "No face detected in image",
                "image": None,
                "landmarks": None,
                "eye_distance": None
            }
        
        # Extract eye coordinates
        left_eye = tuple(landmarks[0])      # (x, y)
        right_eye = tuple(landmarks[1])     # (x, y)
        
        # Calculate eye distance (in pixels)
        eye_distance = float(np.linalg.norm(landmarks[0] - landmarks[1]))
        
    except Exception as e:
        return {
            "success": False,
            "message": f"Landmark detection failed: {str(e)}",
            "image": None,
            "landmarks": None,
            "eye_distance": None
        }
    
    # ========================================================================
    # STEP 4: Apply glasses overlay
    # ========================================================================
    
    try:
        # Build absolute path to metadata
        project_root = Path(__file__).parent.parent
        metadata_path = project_root / "data" / "eyeglasses" / "metadata" / "glasses.json"
        
        overlay = GlassesOverlay(metadata_path=str(metadata_path))
        
        # Verify glasses style is available
        if glasses_style not in overlay.glasses_metadata:
            available = list(overlay.glasses_metadata.keys())
            return {
                "success": False,
                "message": f"Glasses style '{glasses_style}' not found. Available: {', '.join(available)}",
                "image": None,
                "landmarks": None,
                "eye_distance": None
            }
        
        # Apply glasses
        result_image_bgr = overlay.overlay(
            image_bgr.copy(),
            left_eye=left_eye,
            right_eye=right_eye,
            glasses_id=glasses_style
        )
        
    except Exception as e:
        return {
            "success": False,
            "message": f"Glasses overlay failed: {str(e)}",
            "image": None,
            "landmarks": None,
            "eye_distance": None
        }
    
    # ========================================================================
    # STEP 5: Return success with result
    # ========================================================================
    
    return {
        "success": True,
        "message": f"Successfully applied '{glasses_style}' glasses",
        "image": result_image_bgr,
        "landmarks": landmarks.tolist(),
        "eye_distance": eye_distance
    }


if __name__ == "__main__":
    # Simple CLI for testing
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python apply_glasses_to_photo.py <image_path> <glasses_style>")
        print("\nExample:")
        print("  python apply_glasses_to_photo.py photo.jpg round")
        print("  python apply_glasses_to_photo.py photo.jpg sport")
        sys.exit(1)
    
    image_path = sys.argv[1]
    glasses_style = sys.argv[2]
    
    print(f"\nApplying '{glasses_style}' glasses to '{image_path}'...")
    
    result = apply_glasses_to_photo(image_path, glasses_style)
    
    if result["success"]:
        print(f"[OK] {result['message']}")
        print(f"  Eye distance: {result['eye_distance']:.2f} px")
        print(f"  Landmarks: {result['landmarks']}")
        
        # Save result
        output_path = f"{Path(image_path).stem}_with_{glasses_style}.jpg"
        cv2.imwrite(output_path, result["image"])
        print(f"  Saved to: {output_path}")
    else:
        print(f"[ERROR] {result['message']}")
        sys.exit(1)
