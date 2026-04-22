#!/usr/bin/env python3
"""
Glasses metadata endpoints

GET /api/glasses - List all available glasses styles
GET /api/glasses/{glasses_id} - Get single glasses by ID
"""

from fastapi import APIRouter, HTTPException
from pathlib import Path
import json
import base64

router = APIRouter(prefix="/api/glasses", tags=["glasses"])

# Load glasses metadata from new location
PROJECT_ROOT = Path(__file__).resolve().parents[3]
GLASSES_DATA_PATH = Path(__file__).resolve().parents[1] / "glasses_data.json"
GLASSES_IMAGES_PATH = PROJECT_ROOT / "data" / "eyeglasses" / "images"

def load_glasses_data():
    """Load glasses data from JSON file"""
    try:
        with open(GLASSES_DATA_PATH, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading glasses data: {e}")
        return []

def image_to_base64(image_path):
    """Convert image file to base64 data URL"""
    try:
        with open(image_path, 'rb') as f:
            image_data = f.read()
            base64_str = base64.b64encode(image_data).decode('utf-8')
            return f"data:image/png;base64,{base64_str}"
    except Exception as e:
        print(f"Error converting image to base64: {e}")
        return None

@router.get("")
async def get_all_glasses():
    """
    List all available glasses styles with full metadata and base64 images.
    
    Returns:
        List of glasses objects with: id, name, price, category, description, features, image_url, width_ratio, y_offset
    """
    try:
        glasses_list = load_glasses_data()
        
        if not glasses_list:
            return {
                "success": False,
                "message": "No glasses data found",
                "data": []
            }
        
        # Add base64 images to each glasses object
        for glasses in glasses_list:
            image_filename = glasses.get("file")
            image_path = GLASSES_IMAGES_PATH / image_filename if image_filename else None
            
            # Convert to base64
            if image_path and image_path.exists():
                glasses["image_url"] = image_to_base64(str(image_path))
            else:
                glasses["image_url"] = None
        
        return {
            "success": True,
            "message": f"Found {len(glasses_list)} glasses styles",
            "data": glasses_list
        }
    
    except Exception as e:
        return {
            "success": False,
            "message": f"Error loading glasses: {str(e)}",
            "data": []
        }

@router.get("/{glasses_id}")
async def get_glasses_by_id(glasses_id: str):
    """
    Get a single glasses by ID with full metadata and base64 image.
    
    Args:
        glasses_id: The ID of the glasses to retrieve
        
    Returns:
        Single glasses object or 404 error
    """
    try:
        glasses_list = load_glasses_data()
        
        # Find the glasses by ID
        glasses = next((g for g in glasses_list if g["id"] == glasses_id), None)
        
        if not glasses:
            raise HTTPException(status_code=404, detail=f"Glasses '{glasses_id}' not found")
        
        # Add base64 image
        image_filename = glasses.get("file")
        image_path = GLASSES_IMAGES_PATH / image_filename if image_filename else None
        
        if image_path and image_path.exists():
            glasses["image_url"] = image_to_base64(str(image_path))
        else:
            glasses["image_url"] = None
        
        return {
            "success": True,
            "data": glasses
        }
    
    except HTTPException:
        raise
    except Exception as e:
        return {
            "success": False,
            "message": f"Error loading glasses: {str(e)}",
            "data": None
        }
