"""
Simple inference script for facial landmark detection.

Usage:
    python infer_landmarks.py                    # Uses a default sample image
    python infer_landmarks.py --image path/to/image.jpg
"""

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import transforms

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from landmarks.model import LandmarkDetectionNet


def load_model(checkpoint_path: str, device: torch.device) -> LandmarkDetectionNet:
    """Load model from checkpoint."""
    model = LandmarkDetectionNet(num_landmarks=5)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Handle both direct state_dict and wrapped checkpoints
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    return model


def preprocess_image(image_path: str, size: int = 256) -> tuple[torch.Tensor, np.ndarray]:
    """Load and preprocess image."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    original_img = img_rgb.copy()
    
    # Resize to model input size
    img_resized = cv2.resize(img_rgb, (size, size))
    
    # Normalize to [0, 1]
    img_tensor = torch.from_numpy(img_resized).float() / 255.0
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)  # [1, 3, 256, 256]
    
    return img_tensor, original_img


def run_inference(
    model: LandmarkDetectionNet,
    image_tensor: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """Run model inference."""
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        landmarks = model(image_tensor)  # [1, 10]
    
    # Convert to numpy and denormalize (landmarks are in [0, 1])
    landmarks_np = landmarks.cpu().numpy()[0]  # [10]
    
    return landmarks_np


def denormalize_landmarks(landmarks: np.ndarray, img_height: int, img_width: int) -> np.ndarray:
    """Convert normalized landmarks [0, 1] to pixel coordinates."""
    landmarks_pixel = landmarks.copy()
    landmarks_pixel[0::2] *= img_width   # x coordinates
    landmarks_pixel[1::2] *= img_height  # y coordinates
    return landmarks_pixel


def visualize_landmarks(
    original_img: np.ndarray,
    landmarks_pixel: np.ndarray,
) -> None:
    """Visualize landmarks on image."""
    img_copy = original_img.copy()
    
    # Draw landmarks
    for i in range(0, len(landmarks_pixel), 2):
        x, y = landmarks_pixel[i], landmarks_pixel[i+1]
        x, y = int(x), int(y)
        
        # Clamp to image bounds
        x = max(0, min(x, img_copy.shape[1] - 1))
        y = max(0, min(y, img_copy.shape[0] - 1))
        
        # Draw circle and number
        cv2.circle(img_copy, (x, y), 5, (0, 255, 0), -1)
        cv2.putText(img_copy, str(i // 2), (x + 5, y - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    
    # Display
    plt.figure(figsize=(10, 8))
    plt.imshow(img_copy)
    plt.title("Detected Facial Landmarks")
    plt.axis('off')
    plt.tight_layout()
    plt.savefig("landmark_result.png", dpi=100, bbox_inches='tight')
    print("✓ Result saved to landmark_result.png")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Inference script for facial landmark detection")
    parser.add_argument("--image", type=str, default=None, help="Path to input image")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth",
                       help="Path to model checkpoint")
    args = parser.parse_args()
    
    # Use default image if not specified
    if args.image is None:
        default_images = [
            "data/celebA_dataset/img_align_celeba/img_align_celeba/000001.jpg",
            "data/celebA_dataset/img_align_celeba/img_align_celeba/000002.jpg",
        ]
        for img_path in default_images:
            if Path(img_path).exists():
                args.image = img_path
                break
        
        if args.image is None:
            print("Error: No image specified and no default images found.")
            print("Please provide an image path: python infer_landmarks.py --image path/to/image.jpg")
            sys.exit(1)
    
    print(f"Image: {args.image}")
    print(f"Checkpoint: {args.checkpoint}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")
    
    # Load model
    print("Loading model...")
    model = load_model(args.checkpoint, device)
    print("✓ Model loaded\n")
    
    # Load and preprocess image
    print("Loading image...")
    image_tensor, original_img = preprocess_image(args.image)
    print(f"✓ Image loaded: {original_img.shape}\n")
    
    # Run inference
    print("Running inference...")
    landmarks = run_inference(model, image_tensor, device)
    print(f"✓ Landmarks detected (normalized coords):")
    for i in range(0, len(landmarks), 2):
        print(f"  Landmark {i//2}: x={landmarks[i]:.4f}, y={landmarks[i+1]:.4f}")
    print()
    
    # Denormalize landmarks
    landmarks_pixel = denormalize_landmarks(landmarks, original_img.shape[0], original_img.shape[1])
    print("✓ Landmarks in pixel coords:")
    for i in range(0, len(landmarks_pixel), 2):
        print(f"  Landmark {i//2}: x={landmarks_pixel[i]:.1f}, y={landmarks_pixel[i+1]:.1f}")
    print()
    
    # Visualize
    print("Visualizing...")
    visualize_landmarks(original_img, landmarks_pixel)


if __name__ == "__main__":
    main()
