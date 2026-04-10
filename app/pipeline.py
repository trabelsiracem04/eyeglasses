"""
Integrated facial landmark detection pipeline.

Combines face detection and landmark prediction into a single, easy-to-use class.
Handles preprocessing, inference, and coordinate mapping automatically.

Two modes:
- run(): Old pipeline using letterbox resizing to 224x224
- run_v2(): NEW pipeline resizing face crop to 178x218 (training size)
           Works correctly on ANY photo dimension!
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Optional, Tuple

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from face_detection.face_detector import FaceDetector
from glasses.overlay import GlassesOverlay
from landmarks.model import LandmarkDetectionNet
from landmarks.celeba_data_loader import IMAGENET_MEAN, IMAGENET_STD


class GlassesPipeline:
    """
    End-to-end pipeline for facial landmark detection.
    
    Two inference modes:
    1. run(): Legacy mode - letterbox to 224x224
    2. run_v2(): NEW mode - resize to training size 224x224
               Recommended for production use!
    
    Returns 3 facial landmarks: left eye, right eye, nose
    """
    
    # Training size constants
    TRAINING_WIDTH = 224
    TRAINING_HEIGHT = 224
    TRAINING_SIZE = (TRAINING_WIDTH, TRAINING_HEIGHT)
    
    def __init__(
        self,
        model_checkpoint: str | Path,
        device: Optional[str] = None,
        target_size: int = 224,
        face_margin: float = 0.45,
    ):
        """
        Initialize pipeline with trained model checkpoint.
        
        Args:
            model_checkpoint: Path to trained landmark model checkpoint (.pth file)
            device: 'cpu', 'cuda', or None for auto-detection
            target_size: Image size for legacy run() method (default 224)
            face_margin: Relative expansion around detected face bbox for inference crop
        """
        self.target_size = target_size
        self.face_margin = face_margin
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(self.device)
        
        # Initialize face detector
        self.face_detector = FaceDetector(device=str(self.device))
        
        # Load landmark model
        self.model = LandmarkDetectionNet(num_landmarks=3)
        self.model = self.model.to(self.device)
        
        checkpoint = torch.load(model_checkpoint, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        
        # Landmark names for reference
        self.landmark_names = ["L-Eye", "R-Eye", "Nose"]
    
    def _expand_and_square_bbox(
        self,
        bbox: Tuple[int, int, int, int],
        image_shape: Tuple[int, int],
    ) -> Tuple[int, int, int, int]:
        """
        Expand bbox proportionally while preserving CelebA aspect ratio (178:218).

        Uses detected face size as baseline, then applies a configurable relative margin.
        This avoids fixed-pixel crops that misalign landmarks on high-resolution photos.
        Crop is shifted to stay inside image bounds.
        
        The expanded bbox (x1, y1) becomes the crop offset used in denormalization,
        ensuring accurate reverse transform back to original image coordinates.
        
        Args:
            bbox: Original bbox (x1, y1, x2, y2)
            image_shape: Image shape (height, width)
        
        Returns:
            expanded_bbox: Expanded bbox (x1, y1, x2, y2)
        """
        x1, y1, x2, y2 = bbox
        h_img, w_img = image_shape

        # Calculate face center and size
        face_cx = (x1 + x2) / 2.0
        face_cy = (y1 + y2) / 2.0
        face_w = max(1.0, float(x2 - x1))
        face_h = max(1.0, float(y2 - y1))

        # Keep CelebA frame aspect ratio while scaling with detected face size.
        celeba_w, celeba_h = 178.0, 218.0
        base_scale = max(face_w / celeba_w, face_h / celeba_h)
        margin_scale = 1.0 + max(0.0, float(self.face_margin))
        target_w = min(float(w_img), celeba_w * base_scale * margin_scale)
        target_h = min(float(h_img), celeba_h * base_scale * margin_scale)

        # Initial centered box.
        x1_exp = int(round(face_cx - target_w / 2.0))
        y1_exp = int(round(face_cy - target_h / 2.0))
        x2_exp = int(round(face_cx + target_w / 2.0))
        y2_exp = int(round(face_cy + target_h / 2.0))

        # Shift box if it spills outside image boundaries.
        if x1_exp < 0:
            x2_exp -= x1_exp
            x1_exp = 0
        if y1_exp < 0:
            y2_exp -= y1_exp
            y1_exp = 0
        if x2_exp > w_img:
            x1_exp -= (x2_exp - w_img)
            x2_exp = w_img
        if y2_exp > h_img:
            y1_exp -= (y2_exp - h_img)
            y2_exp = h_img

        # Final clamp after shifts.
        x1_exp = max(0, x1_exp)
        y1_exp = max(0, y1_exp)
        x2_exp = min(w_img, x2_exp)
        y2_exp = min(h_img, y2_exp)

        return x1_exp, y1_exp, x2_exp, y2_exp
    
    def _letterbox(
        self, 
        image: np.ndarray, 
        target_size: tuple[int, int]
    ) -> tuple[np.ndarray, float, int, int]:
        """
        Resize image with unchanged aspect ratio and black padding (letterbox).
        
        Args:
            image: Input image (H, W, C)
            target_size: Target size (height, width)
        
        Returns:
            letterboxed: Padded image (target_h, target_w, C)
            scale: Scale factor applied to original image
            pad_x: Horizontal padding offset
            pad_y: Vertical padding offset
        """
        target_h, target_w = target_size
        src_h, src_w = image.shape[:2]
        
        scale = min(target_w / src_w, target_h / src_h)
        resized_w = int(round(src_w * scale))
        resized_h = int(round(src_h * scale))
        
        resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        
        pad_x = (target_w - resized_w) // 2
        pad_y = (target_h - resized_h) // 2
        
        # Create black canvas
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        canvas[pad_y : pad_y + resized_h, pad_x : pad_x + resized_w] = resized
        
        return canvas, scale, pad_x, pad_y
    
    def _preprocess(self, image_rgb: np.ndarray) -> tuple[torch.Tensor, float, int, int]:
        """
        Preprocess image: letterbox + normalize to [0, 1].
        
        Args:
            image_rgb: Input image in RGB format (H, W, 3)
        
        Returns:
            tensor: Preprocessed image tensor (1, 3, 224, 224) in [0, 1]
            scale: Scale factor
            pad_x: Horizontal padding
            pad_y: Vertical padding
        """
        letterboxed, scale, pad_x, pad_y = self._letterbox(
            image_rgb, (self.target_size, self.target_size)
        )
        
        # Convert to tensor: (H, W, 3) -> (3, H, W) -> normalize -> add batch dim
        tensor = torch.from_numpy(letterboxed.transpose(2, 0, 1)).float() / 255.0
        
        # Apply ImageNet normalization (same as training)
        imagenet_mean = torch.from_numpy(IMAGENET_MEAN).view(3, 1, 1)
        imagenet_std = torch.from_numpy(IMAGENET_STD).view(3, 1, 1)
        tensor = (tensor - imagenet_mean) / imagenet_std
        tensor = tensor.unsqueeze(0)
        
        return tensor, scale, pad_x, pad_y
    
    def _denormalize_landmarks(
        self,
        pred_norm: np.ndarray,
        scale: float,
        pad_x: int,
        pad_y: int,
        original_size: tuple[int, int],
    ) -> np.ndarray:
        """
        Map normalized landmarks [0, 1] back to original image coordinates.
        
        Args:
            pred_norm: Normalized predictions (3, 2) in range [0, 1]
            scale: Scale factor from preprocessing
            pad_x: Horizontal padding offset
            pad_y: Vertical padding offset
            original_size: Original image (height, width)
        
        Returns:
            pred: Landmarks in original image coordinates (3, 2)
        """
        pred = pred_norm.copy()
        
        # Scale to letterboxed image [0, target_size]
        pred[:, 0] = pred[:, 0] * self.target_size
        pred[:, 1] = pred[:, 1] * self.target_size
        
        # Remove padding
        pred[:, 0] = (pred[:, 0] - pad_x) / scale
        pred[:, 1] = (pred[:, 1] - pad_y) / scale
        
        # Clip to valid image bounds
        h, w = original_size
        pred[:, 0] = np.clip(pred[:, 0], 0, w - 1)
        pred[:, 1] = np.clip(pred[:, 1], 0, h - 1)
        
        return pred
    
    def _resize_to_training_size(
        self, image: np.ndarray
    ) -> Tuple[np.ndarray, float, float]:
        """
        Resize image directly to training size (224x224).
        
        The model was trained on 224x224 input images.
        Direct resize (not letterbox) ensures model gets familiar input format.
        
        Args:
            image: Input image (H, W, C)
        
        Returns:
            resized: Image resized to training_size (224x224)
            scale_x: Scale factor for X coordinates (src_w -> TRAINING_WIDTH)
            scale_y: Scale factor for Y coordinates (src_h -> TRAINING_HEIGHT)
        """
        src_h, src_w = image.shape[:2]
        
        # Direct resize to training size (224x224)
        resized = cv2.resize(
            image, 
            (self.TRAINING_WIDTH, self.TRAINING_HEIGHT), 
            interpolation=cv2.INTER_LINEAR
        )
        
        # Calculate scale factors for coordinate mapping (SEPARATE for X and Y!)
        # These are DOWNSCALE factors from 224 back to original crop size
        scale_x = src_w / self.TRAINING_WIDTH
        scale_y = src_h / self.TRAINING_HEIGHT
        
        return resized, scale_x, scale_y
    
    def _denormalize_v2(
        self,
        pred_norm: np.ndarray,
        scale_x: float,
        scale_y: float,
        crop_offset: Tuple[int, int],
        original_size: Tuple[int, int],
    ) -> np.ndarray:
        """
        Denormalize landmarks from [0, 1] back to original image coordinates.
        
        Maps landmarks through: [0,1] → [0,224] → [crop] → [original_image]
        Uses separate scale factors for X and Y accuracy.
        
        Args:
            pred_norm: Normalized predictions (3, 2) in [0, 1]
            scale_x: Scale factor for X (TRAINING_WIDTH / crop_w = 224 / crop_w)
            scale_y: Scale factor for Y (TRAINING_HEIGHT / crop_h = 224 / crop_h)
            crop_offset: (x1, y1) offset of crop in original image
            original_size: (height, width) of original image
        
        Returns:
            pred: Landmarks in original image coordinates (3, 2)
        """
        pred = pred_norm.copy()
        
        # Step 1: Map from [0, 1] to [0, training_size (224)]
        pred[:, 0] = pred[:, 0] * self.TRAINING_WIDTH
        pred[:, 1] = pred[:, 1] * self.TRAINING_HEIGHT
        
        # Step 2: Map from training_size back to crop size (REVERSE the scaling!)
        pred[:, 0] = pred[:, 0] / scale_x
        pred[:, 1] = pred[:, 1] / scale_y
        
        # Step 3: Map from crop to original image
        x1, y1 = crop_offset
        pred[:, 0] = pred[:, 0] + x1
        pred[:, 1] = pred[:, 1] + y1
        
        # Step 4: Clip to valid bounds
        h, w = original_size
        pred[:, 0] = np.clip(pred[:, 0], 0, w - 1)
        pred[:, 1] = np.clip(pred[:, 1], 0, h - 1)
        
        return pred

    def run(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        LEGACY: Run pipeline using letterbox to 224x224.
        
        For backward compatibility. Use run_v2() for better results!
        
        Args:
            image: Input image as NumPy array in BGR format (H, W, 3)
                   Typically from cv2.imread() which returns BGR by default
        
        Returns:
            landmarks: Facial landmarks in original image coordinates (3, 2)
                      or None if no face detected
        """
        if image is None or image.size == 0:
            return None
        
        # Convert BGR to RGB for face detection (always assume BGR input from cv2.imread)
        if image.ndim == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image
        
        original_h, original_w = image_rgb.shape[:2]
        
        # Step 1: Detect face
        raw_face_crop, raw_bbox = self.face_detector.detect(image_rgb)
        if raw_face_crop is None:
            return None
        
        # Step 2: Improve bbox
        x1, y1, x2, y2 = self._expand_and_square_bbox(raw_bbox, image_rgb.shape[:2])
        
        if x2 <= x1 or y2 <= y1:
            return None
        
        # Step 3: Crop face region
        face_crop = image_rgb[y1:y2, x1:x2]
        
        if face_crop.size == 0 or face_crop.shape[0] < 10 or face_crop.shape[1] < 10:
            return None
        
        # Step 4: Preprocess (letterbox)
        tensor, scale, pad_x, pad_y = self._preprocess(face_crop)
        
        # Step 5: Inference
        with torch.no_grad():
            pred_norm = self.model(tensor.to(self.device)).cpu().numpy().reshape(3, 2)
        
        # Step 6: Denormalize
        face_h, face_w = face_crop.shape[:2]
        pred_in_face = self._denormalize_landmarks(
            pred_norm, scale, pad_x, pad_y, (face_h, face_w)
        )
        
        # Step 7: Map to original
        pred_in_original = pred_in_face.copy()
        pred_in_original[:, 0] += x1
        pred_in_original[:, 1] += y1
        
        pred_in_original[:, 0] = np.clip(pred_in_original[:, 0], 0, original_w - 1)
        pred_in_original[:, 1] = np.clip(pred_in_original[:, 1], 0, original_h - 1)
        
        return pred_in_original
    
    def run_v2(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        NEW PIPELINE: Face Detection -> Letterbox to 224x224 -> Model
        
        Uses exact same preprocessing as training (letterbox with padding).
        Works correctly on ANY photo dimension!
        
        Workflow:
        1. Detect face using MTCNN
        2. Expand bbox to 178x218 (centered on face)
        3. Crop face region
        4. Apply letterbox preprocessing to 224x224 (with padding, matching training)
        5. Run landmark model
        6. Denormalize through letterbox -> crop -> original image coordinates
        
        Args:
            image: Input image as NumPy array in BGR format (from cv2.imread) (H, W, 3)
        
        Returns:
            landmarks: Facial landmarks in original image coordinates (3, 2)
                      or None if no face detected
        """
        if image is None or image.size == 0:
            return None
        
        # Convert BGR to RGB (standard for face detection)
        if image.ndim == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image
        
        original_h, original_w = image_rgb.shape[:2]
        
        # Step 1: Detect face
        raw_face_crop, raw_bbox = self.face_detector.detect(image_rgb)
        if raw_face_crop is None:
            return None
        
        # Step 2: Expand bbox to 178x218
        x1, y1, x2, y2 = self._expand_and_square_bbox(raw_bbox, image_rgb.shape[:2])
        
        if x2 <= x1 or y2 <= y1:
            return None
        
        # Step 3: Crop face region from original image
        face_crop = image_rgb[y1:y2, x1:x2]
        
        if face_crop.size == 0 or face_crop.shape[0] < 10 or face_crop.shape[1] < 10:
            return None
        
        # Step 4: Apply LETTERBOX preprocessing (matching training exactly!)
        # This resizes with padding to 224x224, transforming landmarks accordingly
        letterboxed, scale, pad_x, pad_y = self._letterbox(
            face_crop, (self.TRAINING_HEIGHT, self.TRAINING_WIDTH)
        )
        
        # Step 5: Normalize and create tensor (with ImageNet normalization to match training)
        tensor = torch.from_numpy(letterboxed.transpose(2, 0, 1)).float() / 255.0
        
        # Apply ImageNet normalization (same as training)
        imagenet_mean = torch.from_numpy(IMAGENET_MEAN).view(3, 1, 1)
        imagenet_std = torch.from_numpy(IMAGENET_STD).view(3, 1, 1)
        tensor = (tensor - imagenet_mean) / imagenet_std
        tensor = tensor.unsqueeze(0)
        
        # Step 6: Inference
        with torch.no_grad():
            pred_norm = self.model(tensor.to(self.device)).cpu().numpy().reshape(3, 2)
        
        # Step 7: Denormalize through letterbox -> crop -> original image coordinates
        # This reverses: [0,1] -> letterbox space -> crop space -> original image space
        pred_in_crop = self._denormalize_landmarks(
            pred_norm,
            scale,
            pad_x,
            pad_y,
            (face_crop.shape[0], face_crop.shape[1])
        )
        
        # Step 8: Map from crop coordinates to original image coordinates
        pred_in_original = pred_in_crop.copy()
        pred_in_original[:, 0] += x1
        pred_in_original[:, 1] += y1
        
        # Clip to valid bounds
        pred_in_original[:, 0] = np.clip(pred_in_original[:, 0], 0, original_w - 1)
        pred_in_original[:, 1] = np.clip(pred_in_original[:, 1], 0, original_h - 1)
        
        return pred_in_original
    
    def visualize(
        self,
        image: np.ndarray,
        landmarks: np.ndarray,
        output_path: Optional[str | Path] = None,
    ) -> np.ndarray:
        """
        Draw landmarks on image for visualization.
        
        Args:
            image: Input image in RGB format (H, W, 3)
            landmarks: Predicted landmarks (3, 2)
            output_path: Optional path to save visualization
        
        Returns:
            vis: Image with landmarks drawn (H, W, 3)
        """
        vis = image.copy()
        
        for i, (x, y) in enumerate(landmarks):
            xi, yi = int(round(x)), int(round(y))
            cv2.circle(vis, (xi, yi), 4, (0, 255, 0), -1)
            cv2.putText(
                vis,
                self.landmark_names[i],
                (xi + 6, yi - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 220, 0),
                1,
                cv2.LINE_AA,
            )
        
        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            vis_bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(output_path), vis_bgr)
        
        return vis

    def run_with_glasses(
        self,
        image_rgb: np.ndarray,
        glasses_style: str = "aviator",
        overlay_system: Optional[GlassesOverlay] = None,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Run landmark detection and overlay glasses in one call.

        Args:
            image_rgb: Input image in RGB format
            glasses_style: Glasses style identifier from metadata
            overlay_system: Optional pre-initialized GlassesOverlay for reuse

        Returns:
            result_rgb: Output image with glasses, or None if no face detected
            landmarks: Predicted landmarks (3, 2), or None if no face detected
        """
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        landmarks = self.run_v2(image_bgr)
        if landmarks is None:
            return None, None

        left_eye = tuple(landmarks[0])
        right_eye = tuple(landmarks[1])

        overlay = overlay_system or GlassesOverlay()
        result_rgb = overlay.overlay(image_rgb, left_eye, right_eye, glasses_style)

        return result_rgb, landmarks


def main() -> None:
    """CLI entrypoint for integrated landmark detection + glasses overlay."""
    if len(sys.argv) < 2:
        print("Usage: python app/pipeline.py <image_path> [glasses_style]")
        print("Available styles: aviator, round, square, sport, thin_frame")
        sys.exit(1)

    image_path = Path(sys.argv[1])
    glasses_style = sys.argv[2] if len(sys.argv) > 2 else "aviator"

    if not image_path.exists():
        print(f"[ERROR] Image not found: {image_path}")
        sys.exit(1)

    project_root = Path(__file__).resolve().parents[1]
    checkpoint = project_root / "checkpoints" / "best_model.pth"
    if not checkpoint.exists():
        print(f"[ERROR] Model not found: {checkpoint}")
        sys.exit(1)

    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        print(f"[ERROR] Failed to load image: {image_path}")
        sys.exit(1)

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    try:
        pipeline = GlassesPipeline(model_checkpoint=str(checkpoint), device="cpu")
        overlay_system = GlassesOverlay()
        result_rgb, landmarks = pipeline.run_with_glasses(
            image_rgb=img_rgb,
            glasses_style=glasses_style,
            overlay_system=overlay_system,
        )

        if result_rgb is None or landmarks is None:
            print("[ERROR] No face detected in image")
            sys.exit(1)

        output_path = project_root / "test_output" / f"{image_path.stem}_with_{glasses_style}.jpg"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR))

        left_eye = np.array(landmarks[0])
        right_eye = np.array(landmarks[1])

        print("\n" + "=" * 80)
        print("PIPELINE COMPLETE")
        print("=" * 80)
        print(f"Input image  : {image_path}")
        print(f"Glasses style: {glasses_style}")
        print(f"Output image : {output_path}")
        print("Landmarks    : 3 detected successfully")
        print(f"Eye distance : {np.linalg.norm(right_eye - left_eye):.2f} pixels")
    except Exception as e:
        print(f"[ERROR] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
