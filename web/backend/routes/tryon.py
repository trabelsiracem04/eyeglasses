#!/usr/bin/env python3
"""
Try-on endpoint

POST /api/tryon - Apply glasses to uploaded photo
"""

from fastapi import APIRouter, UploadFile, Form, HTTPException
from pathlib import Path
import tempfile
import base64
import cv2
import json
import sys

# Add parent directories to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from utils.apply_glasses_to_photo import apply_glasses_to_photo

router = APIRouter(prefix="/api", tags=["tryon"])

# Load glasses metadata for validation
# Use new extended glasses_data.json as single source of truth
GLASSES_DATA_PATH = Path(__file__).parent.parent / "glasses_data.json"
CHECKPOINT_PATH = Path(__file__).parent.parent.parent.parent / "checkpoints" / "best_model.pth"

def load_glasses_metadata():
    """Load glasses metadata from JSON file - returns dict keyed by ID for fast lookup"""
    try:
        with open(GLASSES_DATA_PATH, 'r') as f:
            glasses_list = json.load(f)
            # Convert list to dict keyed by ID for validation
            return {g["id"]: g for g in glasses_list}
    except Exception as e:
        print(f"Error loading glasses metadata from {GLASSES_DATA_PATH}: {e}")
        return {}

def image_to_base64(image_bgr):
    """Convert OpenCV BGR image to base64 PNG string"""
    try:
        _, buffer = cv2.imencode('.jpg', image_bgr)
        base64_str = base64.b64encode(buffer).decode('utf-8')
        return f"data:image/jpeg;base64,{base64_str}"
    except Exception as e:
        raise Exception(f"Error encoding image: {str(e)}")

@router.post("/tryon")
async def try_on_glasses(
    photo: UploadFile,
    glasses_id: str = Form(...)
):
    """
    Apply glasses to uploaded photo.
    
    Args:
        photo: Image file (jpg, png, webp)
        glasses_id: Glasses style ID (e.g., "round", "square", "sport")
    
    Returns:
        JSON with result image (base64), landmarks, eye distance
    """
    
    print(f"[DEBUG] Try-on request received: glasses_id={glasses_id}, content_type={photo.content_type}")
    
    # Validate glasses style
    metadata = load_glasses_metadata()
    print(f"[DEBUG] Available glasses: {list(metadata.keys())}")
    
    if glasses_id not in metadata:
        print(f"[DEBUG] Invalid glasses style: {glasses_id}")
        raise HTTPException(
            status_code=400,
            detail=f"Invalid glasses style: '{glasses_id}'. Available: {list(metadata.keys())}"
        )
    
    # Validate file format
    if photo.content_type not in ["image/jpeg", "image/png", "image/webp"]:
        print(f"[DEBUG] Invalid content type: {photo.content_type}")
        raise HTTPException(
            status_code=400,
            detail=f"Invalid image format: {photo.content_type}. Allowed: jpg, png, webp"
        )
    
    # Validate file size (max 10MB)
    photo_data = await photo.read()
    print(f"[DEBUG] File size: {len(photo_data)} bytes")
    
    if len(photo_data) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="Image file too large (max 10MB)"
        )
    
    temp_image_path = None
    
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(photo_data)
            temp_image_path = tmp.name
        
        print(f"[DEBUG] Saved temp file: {temp_image_path}")
        print(f"[DEBUG] Checkpoint path: {CHECKPOINT_PATH}")
        print(f"[DEBUG] Checkpoint exists: {Path(CHECKPOINT_PATH).exists()}")
        
        # Apply glasses using the utility function
        print(f"[DEBUG] Calling apply_glasses_to_photo...")
        result = apply_glasses_to_photo(
            image_path=temp_image_path,
            glasses_style=glasses_id,
            checkpoint_path=str(CHECKPOINT_PATH)
        )
        
        print(f"[DEBUG] Result success: {result['success']}, message: {result['message']}")
        
        # Check if operation was successful
        if not result["success"]:
            raise HTTPException(
                status_code=400,
                detail=result["message"]
            )
        
        # Convert result image to base64
        result_image_base64 = image_to_base64(result["image"])
        
        # Return response
        return {
            "success": True,
            "message": result["message"],
            "image_base64": result_image_base64,
            "landmarks": result["landmarks"],
            "eye_distance": round(result["eye_distance"], 2)
        }
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"[ERROR] Error in try_on_glasses: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Error processing image: {str(e)}"
        )
    
    finally:
        # Clean up temporary file
        if temp_image_path and Path(temp_image_path).exists():
            try:
                Path(temp_image_path).unlink()
            except:
                pass
