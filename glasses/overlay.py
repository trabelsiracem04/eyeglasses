"""
Glasses Overlay Module

This module provides the GlassesOverlay class for overlaying glasses on face images
using eye landmark coordinates. The class handles:
- Loading glasses metadata and PNG images
- Computing glasses size based on eye distance
- Computing rotation angle from eye positions
- Placing glasses at the correct position on the face
- Blending glasses with transparency preservation

Key Features:
- All dimensions scale from eye_distance (no hardcoded pixel sizes)
- Aspect ratio preservation for glasses images
- Proper rotation handling with alpha channel preservation
- Configurable glasses styles via JSON metadata
- Robust error handling and validation
"""

import json
import math
from pathlib import Path
from typing import Tuple, Optional

import cv2
import numpy as np


class GlassesOverlay:
    """
    A class to overlay glasses on face images using eye landmarks.
    
    This class:
    1. Loads glasses metadata from JSON configuration
    2. Loads glasses images with transparency
    3. Computes glasses placement and rotation from eye coordinates
    4. Blends glasses onto the face image while preserving transparency
    
    Attributes:
        metadata_path (Path): Path to glasses.json metadata file
        images_dir (Path): Directory containing glasses PNG images
        glasses_metadata (dict): Loaded metadata for all glasses styles
        cache (dict): Cache for loaded glasses images to avoid reloading
    """
    
    def __init__(self, metadata_path: str = "data/eyeglasses/metadata/glasses.json"):
        """
        Initialize the GlassesOverlay class.
        
        Args:
            metadata_path (str): Path to the glasses.json metadata file.
                                Contains configuration for different glasses styles.
        
        Raises:
            FileNotFoundError: If metadata file doesn't exist
            json.JSONDecodeError: If JSON is malformed
        """
        # Convert to Path object for cross-platform compatibility
        self.metadata_path = Path(metadata_path)
        
        # Derive images directory from metadata path (one level up from metadata/)
        # Preferred layout: data/eyeglasses/images
        self.images_dir = self.metadata_path.parent.parent / "images"
        
        # Backward-compatible fallback for older nested layout: data/eyeglasses/eyeglasses/images
        if not self.images_dir.exists():
            legacy_images_dir = self.metadata_path.parent.parent / "eyeglasses" / "images"
            if legacy_images_dir.exists():
                self.images_dir = legacy_images_dir
        
        # Validate that metadata file exists
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {self.metadata_path}")
        
        # Load metadata from JSON file
        # This contains width_ratio, y_offset, and filename for each glasses style
        self._load_metadata()
        
        # Initialize image cache to avoid reloading the same image multiple times
        # Key: glasses_id, Value: (image array, original dimensions)
        self.cache = {}
        
        print(f"[INFO] GlassesOverlay initialized")
        print(f"[INFO] Metadata path: {self.metadata_path}")
        print(f"[INFO] Images directory: {self.images_dir}")
        print(f"[INFO] Available glasses styles: {list(self.glasses_metadata.keys())}")
    
    def _load_metadata(self) -> None:
        """
        Load glasses metadata from JSON file.
        
        The JSON structure should be:
        {
            "glasses_id": {
                "file": "filename.png",
                "width_ratio": 1.82,
                "y_offset": 0.09
            },
            ...
        }
        
        Raises:
            json.JSONDecodeError: If JSON is malformed
            KeyError: If required fields are missing
        """
        try:
            with open(self.metadata_path, 'r') as f:
                self.glasses_metadata = json.load(f)
            print(f"[SUCCESS] Loaded metadata for {len(self.glasses_metadata)} glasses styles")
        except json.JSONDecodeError as e:
            raise json.JSONDecodeError(
                f"Failed to parse JSON metadata: {str(e)}", 
                e.doc, 
                e.pos
            )
        except Exception as e:
            raise Exception(f"Error loading metadata: {str(e)}")
    
    def _load_glasses_image(self, glasses_id: str) -> Tuple[np.ndarray, Tuple[int, int]]:
        """
        Load glasses PNG image with alpha channel.
        
        This method:
        1. Checks cache to avoid reloading
        2. Loads the PNG file with alpha channel (IMREAD_UNCHANGED)
        3. Validates that image has 4 channels (BGRA)
        4. Stores in cache for future use
        
        Args:
            glasses_id (str): Identifier for glasses style (key in glasses.json)
        
        Returns:
            Tuple[np.ndarray, Tuple[int, int]]: 
                - np.ndarray: Image with BGRA channels
                - Tuple[int, int]: Original image dimensions (height, width)
        
        Raises:
            KeyError: If glasses_id not found in metadata
            FileNotFoundError: If image file doesn't exist
            ValueError: If image doesn't have alpha channel
        """
        # Return from cache if already loaded
        if glasses_id in self.cache:
            return self.cache[glasses_id]
        
        # Validate glasses_id exists in metadata
        if glasses_id not in self.glasses_metadata:
            available = list(self.glasses_metadata.keys())
            raise KeyError(
                f"Glasses style '{glasses_id}' not found. "
                f"Available styles: {available}"
            )
        
        # Get filename from metadata
        filename = self.glasses_metadata[glasses_id]["file"]
        image_path = self.images_dir / filename
        
        # Validate file exists
        # Fallback: tolerate metadata/file naming differences like
        # thin_frame.png <-> thin frame.png.
        if not image_path.exists():
            stem = Path(filename).stem
            suffix = Path(filename).suffix
            fallback_candidates = [
                self.images_dir / f"{stem.replace('_', ' ')}{suffix}",
                self.images_dir / f"{stem.replace(' ', '_')}{suffix}",
            ]
            for candidate in fallback_candidates:
                if candidate.exists():
                    image_path = candidate
                    break

        if not image_path.exists():
            raise FileNotFoundError(
                f"Glasses image not found: {image_path}\n"
                f"Expected location: {self.images_dir}"
            )
        
        # Load image with alpha channel (UNCHANGED preserves RGBA if present)
        # cv2.IMREAD_UNCHANGED keeps 4 channels if available (BGRA)
        img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        
        # Validate image loaded successfully
        if img is None:
            raise IOError(f"Failed to load image: {image_path}")
        
        # Validate image has alpha channel (must be 4 channels: BGRA)
        if img.shape[2] != 4:
            raise ValueError(
                f"Glasses image must have alpha channel (RGBA). "
                f"Got {img.shape[2]} channels from {image_path}"
            )
        
        # Store original dimensions for reference
        original_dims = (img.shape[0], img.shape[1])  # (height, width)
        
        # Cache the image to avoid reloading
        self.cache[glasses_id] = (img, original_dims)
        
        print(f"[SUCCESS] Loaded glasses image: {glasses_id} ({filename})")
        
        return img, original_dims
    
    def _compute_eye_distance(self, left_eye: Tuple[float, float], 
                             right_eye: Tuple[float, float]) -> float:
        """
        Compute Euclidean distance between two eye points.
        
        This distance is used as the reference scale for:
        - Glasses width calculation
        - Glasses vertical offset
        - All other proportional measurements
        
        Args:
            left_eye (Tuple[float, float]): (x, y) coordinates of left eye
            right_eye (Tuple[float, float]): (x, y) coordinates of right eye
        
        Returns:
            float: Euclidean distance between the two eyes
        """
        x1, y1 = left_eye
        x2, y2 = right_eye
        
        # Calculate distance using Pythagorean theorem
        # distance = sqrt((x2 - x1)^2 + (y2 - y1)^2)
        distance = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        
        return distance
    
    def _compute_glasses_width(self, eye_distance: float, 
                              glasses_id: str) -> float:
        """
        Compute the target width of glasses based on eye distance.
        
        Formula: glasses_width = eye_distance × width_ratio
        
        The width_ratio from metadata determines how many times wider
        the glasses should be compared to the eye distance. This ensures
        glasses fit naturally on any face size.
        
        Args:
            eye_distance (float): Distance between left and right eye
            glasses_id (str): Identifier for glasses style
        
        Returns:
            float: Target width for glasses in pixels
        """
        # Get width_ratio from metadata for this glasses style
        width_ratio = self.glasses_metadata[glasses_id]["width_ratio"]
        
        # Compute target width by scaling eye distance
        # A ratio of 1.82 means glasses will be 1.82x the eye distance
        glasses_width = eye_distance * width_ratio
        
        return glasses_width
    
    def _compute_glasses_height(self, original_img: np.ndarray, 
                                target_width: float) -> float:
        """
        Compute target height preserving aspect ratio.
        
        This ensures glasses are not distorted when resized.
        
        Formula: target_height = (original_height / original_width) × target_width
        
        Args:
            original_img (np.ndarray): Original glasses image (BGRA)
            target_width (float): Target width we computed
        
        Returns:
            float: Target height that maintains aspect ratio
        """
        # Get original dimensions
        original_height, original_width = original_img.shape[:2]
        
        # Compute aspect ratio (height / width)
        aspect_ratio = original_height / original_width
        
        # Scale height based on width to preserve aspect ratio
        # If width increases by 2x, height also increases by 2x
        target_height = target_width * aspect_ratio
        
        return target_height
    
    def _compute_rotation_angle(self, left_eye: Tuple[float, float], 
                                right_eye: Tuple[float, float]) -> float:
        """
        Compute rotation angle from eye positions.
        
        The angle represents the tilt of the line connecting both eyes.
        This is important because faces can be tilted, and glasses should
        align with the face tilt.
        
        Formula: angle = -atan2(dy, dx) where:
            - dx = right_eye.x - left_eye.x (horizontal difference)
            - dy = right_eye.y - left_eye.y (vertical difference)
            - The negative sign accounts for image coordinates (y increases downward)
        
        In standard math coordinates, positive y is up, so atan2 gives the correct angle.
        However, in image coordinates, positive y is DOWN, so we negate the angle
        to get the correct visual rotation direction.
        
        Result is converted to degrees for OpenCV rotation.
        
        Args:
            left_eye (Tuple[float, float]): (x, y) coordinates of left eye
            right_eye (Tuple[float, float]): (x, y) coordinates of right eye
        
        Returns:
            float: Rotation angle in degrees (positive = counter-clockwise)
        """
        x1, y1 = left_eye
        x2, y2 = right_eye
        
        # Compute differences
        dx = x2 - x1
        dy = y2 - y1
        
        # Compute angle using atan2 (more stable than atan)
        # atan2 handles all quadrants correctly
        angle_rad = math.atan2(dy, dx)
        
        # Convert from radians to degrees
        # Negate because image coordinates have y increasing downward (opposite of math)
        # This ensures glasses rotate in the correct visual direction
        angle_deg = -math.degrees(angle_rad)
        
        return angle_deg
    
    def _compute_placement_center(self, left_eye: Tuple[float, float], 
                                  right_eye: Tuple[float, float],
                                  eye_distance: float,
                                  glasses_id: str) -> Tuple[float, float]:
        """
        Compute the center position where glasses should be placed.
        
        This position is:
        1. The midpoint between both eyes (horizontally and vertically centered)
        2. Shifted down by eye_distance × y_offset
        
        The y_offset allows different glasses styles to sit higher or lower
        on the face (e.g., aviator sits lower than thin frames).
        
        Args:
            left_eye (Tuple[float, float]): (x, y) coordinates of left eye
            right_eye (Tuple[float, float]): (x, y) coordinates of right eye
            eye_distance (float): Distance between eyes
            glasses_id (str): Identifier for glasses style
        
        Returns:
            Tuple[float, float]: (center_x, center_y) position for glasses placement
        """
        # Get y_offset from metadata (how much to shift down)
        y_offset = self.glasses_metadata[glasses_id]["y_offset"]
        
        # Compute midpoint between both eyes
        # This is the natural horizontal and vertical center
        center_x = (left_eye[0] + right_eye[0]) / 2.0
        center_y = (left_eye[1] + right_eye[1]) / 2.0
        
        # Shift down by eye_distance × y_offset
        # This accounts for glasses sitting below the eye line
        # Different styles have different offsets (aviator=0.09, thin_frame=0.12)
        vertical_shift = eye_distance * y_offset
        center_y += vertical_shift
        
        return (center_x, center_y)
    
    def _rotate_image_with_alpha(self, img: np.ndarray, angle: float, 
                                 center: Tuple[float, float]) -> np.ndarray:
        """
        Rotate image around its center while preserving alpha channel.
        
        This method:
        1. Computes rotation matrix using cv2.getRotationMatrix2D
        2. Applies rotation using cv2.warpAffine
        3. Handles all 4 channels (BGRA) to preserve transparency
        
        Args:
            img (np.ndarray): Input image in BGRA format
            angle (float): Rotation angle in degrees (positive = counter-clockwise)
            center (Tuple[float, float]): Center point for rotation (in image coordinates)
        
        Returns:
            np.ndarray: Rotated image in BGRA format with same size
        """
        # Get image dimensions
        height, width = img.shape[:2]
        
        # Compute rotation matrix
        # This matrix defines the transformation for rotation
        # Parameters: center_point, angle_degrees, scale_factor(1.0=no scaling)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Apply rotation to all channels (including alpha)
        # INTER_LINEAR provides good quality interpolation
        # borderMode=BORDER_CONSTANT keeps transparency for empty areas
        rotated = cv2.warpAffine(
            img,
            rotation_matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0)  # Transparent black for BGRA
        )
        
        return rotated
    
    def _resize_image(self, img: np.ndarray, new_width: float, 
                     new_height: float) -> np.ndarray:
        """
        Resize image to new dimensions while preserving alpha channel.
        
        Uses INTER_LINEAR interpolation for good quality resizing.
        
        Args:
            img (np.ndarray): Input image in BGRA format
            new_width (float): Target width in pixels
            new_height (float): Target height in pixels
        
        Returns:
            np.ndarray: Resized image in BGRA format
        """
        # Convert dimensions to integers (cv2.resize requires int)
        new_width = int(round(new_width))
        new_height = int(round(new_height))
        
        # Resize image - INTER_LINEAR provides good quality
        # Preserves all 4 channels (BGRA)
        resized = cv2.resize(
            img,
            (new_width, new_height),
            interpolation=cv2.INTER_LINEAR
        )
        
        return resized
    
    def _blend_with_alpha(self, background: np.ndarray, 
                         foreground: np.ndarray,
                         position: Tuple[int, int]) -> np.ndarray:
        """
        Blend foreground image onto background using alpha channel.
        
        This method:
        1. Extracts alpha channel from foreground
        2. Handles boundary cases (partial overlaps)
        3. Performs per-pixel alpha blending
        4. Returns properly composited image
        
        Formula for each pixel:
        result = background * (1 - alpha) + foreground * alpha
        
        Args:
            background (np.ndarray): Background image (BGR, 3 channels)
            foreground (np.ndarray): Foreground image to blend (BGRA, 4 channels)
            position (Tuple[int, int]): (x, y) position to place foreground
        
        Returns:
            np.ndarray: Blended image (BGR, 3 channels)
        """
        # Make a copy to avoid modifying the original
        result = background.copy()
        
        # Get dimensions
        fg_height, fg_width = foreground.shape[:2]
        bg_height, bg_width = background.shape[:2]
        x, y = int(position[0]), int(position[1])
        
        # Compute the region where foreground overlaps with background
        # Handle cases where foreground extends beyond image boundaries
        
        # Compute foreground region that's inside background
        fg_x_start = max(0, -x)  # Offset in foreground image
        fg_y_start = max(0, -y)
        fg_x_end = min(fg_width, bg_width - x)
        fg_y_end = min(fg_height, bg_height - y)
        
        # Compute background region
        bg_x_start = max(0, x)  # Position in background image
        bg_y_start = max(0, y)
        bg_x_end = min(bg_width, x + fg_width)
        bg_y_end = min(bg_height, y + fg_height)
        
        # Skip if no overlap
        if (fg_x_end <= fg_x_start or fg_y_end <= fg_y_start or 
            bg_x_end <= bg_x_start or bg_y_end <= bg_y_start):
            return result
        
        # Extract regions
        fg_region = foreground[fg_y_start:fg_y_end, fg_x_start:fg_x_end]
        bg_region = result[bg_y_start:bg_y_end, bg_x_start:bg_x_end]
        
        # Extract alpha channel from foreground (4th channel)
        # Normalize to [0, 1] by dividing by 255
        alpha = fg_region[:, :, 3].astype(float) / 255.0
        
        # Extract BGR channels from foreground (first 3 channels)
        fg_bgr = fg_region[:, :, :3].astype(float)
        
        # Convert background region to float for calculations
        bg_bgr = bg_region.astype(float)
        
        # Perform alpha blending for each pixel
        # result_pixel = bg_pixel * (1 - alpha) + fg_pixel * alpha
        blended = (bg_bgr * (1 - alpha)[:, :, np.newaxis] + 
                   fg_bgr * alpha[:, :, np.newaxis])
        
        # Convert back to uint8 (0-255 range)
        blended = np.clip(blended, 0, 255).astype(np.uint8)
        
        # Place blended region back into result
        result[bg_y_start:bg_y_end, bg_x_start:bg_x_end] = blended
        
        return result
    
    def overlay(self, face_image: np.ndarray, 
                left_eye: Tuple[float, float],
                right_eye: Tuple[float, float],
                glasses_id: str) -> np.ndarray:
        """
        Main method: overlay glasses on face image using eye landmarks.
        
        This method orchestrates the entire process:
        1. Load glasses image with transparency
        2. Compute glasses size from eye distance
        3. Compute rotation angle from eye positions
        4. Compute placement center with y-offset
        5. Resize and rotate glasses
        6. Blend onto face image
        
        Args:
            face_image (np.ndarray): Background face image (BGR format, 3 channels)
            left_eye (Tuple[float, float]): (x, y) coordinates of left eye
            right_eye (Tuple[float, float]): (x, y) coordinates of right eye
            glasses_id (str): Identifier for glasses style (key from glasses.json)
        
        Returns:
            np.ndarray: Face image with glasses overlaid (BGR format, 3 channels)
        
        Raises:
            ValueError: If coordinates are invalid or out of bounds
            KeyError: If glasses_id not found
            FileNotFoundError: If glasses image not found
        """
        # Validate input image
        if face_image is None or face_image.size == 0:
            raise ValueError("Invalid face image")
        
        # Validate eye coordinates are within image bounds
        img_h, img_w = face_image.shape[:2]
        for eye, name in [(left_eye, "left_eye"), (right_eye, "right_eye")]:
            x, y = eye
            if not (0 <= x < img_w and 0 <= y < img_h):
                print(f"[WARNING] {name} coordinates {eye} out of bounds ({img_w}x{img_h})")
        
        print(f"\n[INFO] Starting glasses overlay for style: {glasses_id}")
        print(f"[INFO] Left eye: {left_eye}, Right eye: {right_eye}")
        
        # Step 1: Load glasses image with alpha channel
        glasses_img, original_dims = self._load_glasses_image(glasses_id)
        print(f"[DEBUG] Loaded glasses image: {original_dims}")
        
        # Step 2: Compute reference distance between eyes
        eye_distance = self._compute_eye_distance(left_eye, right_eye)
        print(f"[DEBUG] Eye distance: {eye_distance:.2f} pixels")
        
        # Step 3: Compute glasses width based on eye distance
        target_width = self._compute_glasses_width(eye_distance, glasses_id)
        print(f"[DEBUG] Target glasses width: {target_width:.2f} pixels")
        
        # Step 4: Compute target height preserving aspect ratio
        target_height = self._compute_glasses_height(glasses_img, target_width)
        print(f"[DEBUG] Target glasses height: {target_height:.2f} pixels")
        
        # Step 5: Compute rotation angle from eye positions
        rotation_angle = self._compute_rotation_angle(left_eye, right_eye)
        print(f"[DEBUG] Rotation angle: {rotation_angle:.2f} degrees")
        
        # Step 6: Compute placement center (midpoint + y_offset)
        placement_center = self._compute_placement_center(
            left_eye, right_eye, eye_distance, glasses_id
        )
        print(f"[DEBUG] Placement center: ({placement_center[0]:.2f}, {placement_center[1]:.2f})")
        
        # Step 7: Resize glasses to computed dimensions
        resized_glasses = self._resize_image(glasses_img, target_width, target_height)
        print(f"[DEBUG] Resized glasses to: {resized_glasses.shape}")
        
        # Step 8: Rotate glasses around its center
        # The center for rotation is the image center (not placement center)
        glasses_center = (target_width / 2.0, target_height / 2.0)
        rotated_glasses = self._rotate_image_with_alpha(
            resized_glasses, rotation_angle, glasses_center
        )
        print(f"[DEBUG] Rotated glasses by: {rotation_angle:.2f} degrees")
        
        # Step 9: Compute top-left position for placement
        # The placement_center is where glasses should be centered
        # So top-left = center - (width/2, height/2)
        top_left_x = placement_center[0] - target_width / 2.0
        top_left_y = placement_center[1] - target_height / 2.0
        top_left = (top_left_x, top_left_y)
        print(f"[DEBUG] Top-left position: ({top_left_x:.2f}, {top_left_y:.2f})")
        
        # Step 10: Blend glasses onto face image using alpha channel
        result = self._blend_with_alpha(face_image, rotated_glasses, top_left)
        print(f"[SUCCESS] Glasses overlaid successfully")
        
        return result


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    """
    Example demonstrating how to use the GlassesOverlay class.
    """
    import sys
    from pathlib import Path
    
    # Initialize glasses overlay system
    try:
        overlay_system = GlassesOverlay()
    except Exception as e:
        print(f"[ERROR] Failed to initialize: {e}")
        sys.exit(1)
    
    # Example: Load a face image and overlay glasses
    # This is a template - replace with your actual image and eye coordinates
    face_img_path = "test_image.jpg"
    if Path(face_img_path).exists():
        # Load face image in BGR format (OpenCV standard)
        face_img = cv2.imread(face_img_path)
        
        # Example eye coordinates (these should come from your landmark detector)
        # Format: (x, y) where (0,0) is top-left
        left_eye_coords = (150, 100)
        right_eye_coords = (250, 100)
        
        # Overlay glasses (try different styles)
        for glasses_style in ["aviator", "round", "square", "sport", "thin_frame"]:
            try:
                result = overlay_system.overlay(
                    face_img,
                    left_eye_coords,
                    right_eye_coords,
                    glasses_style
                )
                
                # Save result
                output_path = f"face_with_{glasses_style}.jpg"
                cv2.imwrite(output_path, result)
                print(f"[SUCCESS] Saved result to: {output_path}")
                
            except Exception as e:
                print(f"[ERROR] Failed to overlay {glasses_style}: {e}")
