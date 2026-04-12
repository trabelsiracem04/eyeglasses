#!/usr/bin/env python3
"""
Glasses metadata endpoints

GET /api/glasses - List all available glasses styles
GET /api/glasses/{glasses_id}/preview - Get preview image for glasses style
"""

from fastapi import APIRouter, HTTPException
from pathlib import Path
import json
import base64

router = APIRouter(prefix="/api/glasses", tags=["glasses"])

# Load glasses metadata
GLASSES_METADATA_PATH = Path(__file__).parent.parent.parent.parent / "data" / "eyeglasses" / "metadata" / "glasses.json"
GLASSES_IMAGES_PATH = Path(__file__).parent.parent.parent.parent / "data" / "eyeglasses" / "images"

def load_glasses_metadata():
    """Load glasses metadata from JSON file"""
    try:
        with open(GLASSES_METADATA_PATH, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading glasses metadata: {e}")
        return {}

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
    List all available glasses styles with metadata and base64 images.
    
    Returns:
        Dictionary with success status and glasses data
    """
    try:
        metadata = load_glasses_metadata()
        
        if not metadata:
            return {
                "success": False,
                "message": "No glasses metadata found",
                "data": []
            }
        
        # Format glasses data for frontend
        glasses_list = []
        for glasses_id, glasses_data in metadata.items():
            # Get image filename
            image_filename = glasses_data.get("file")
            image_path = GLASSES_IMAGES_PATH / image_filename if image_filename else None
            
            # Convert to base64
            image_base64 = None
            if image_path and image_path.exists():
                image_base64 = image_to_base64(str(image_path))
            
            glasses_list.append({
                "id": glasses_id,
                "name": glasses_data.get("name", glasses_id.replace("_", " ").title()),
                "description": glasses_data.get("description", ""),
                "price": glasses_data.get("price", ""),
                "tags": glasses_data.get("tags", []),
                "image_url": image_base64,  # Now returns base64 data URL
                "width_ratio": glasses_data.get("width_ratio", 2.5),
                "y_offset": glasses_data.get("y_offset", 0.0)
            })
        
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
