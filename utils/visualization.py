from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from matplotlib import pyplot as plt


def _draw_circle_numpy(
    image: np.ndarray,
    center: Tuple[int, int],
    radius: int,
    color: Tuple[int, int, int],
    thickness: int,
) -> None:
    """Draw a circle using NumPy indexing on an RGB uint8 image."""
    h, w = image.shape[:2]
    cx, cy = center

    # Bounding box clipped to image limits.
    x0 = max(0, cx - radius)
    x1 = min(w - 1, cx + radius)
    y0 = max(0, cy - radius)
    y1 = min(h - 1, cy + radius)

    if x0 > x1 or y0 > y1:
        return

    ys, xs = np.ogrid[y0:y1 + 1, x0:x1 + 1]
    dist2 = (xs - cx) ** 2 + (ys - cy) ** 2
    outer = dist2 <= radius ** 2

    if thickness < 0:
        mask = outer
    else:
        inner_radius = max(0, radius - thickness)
        inner = dist2 < inner_radius ** 2
        mask = outer & (~inner)

    image[y0:y1 + 1, x0:x1 + 1][mask] = np.array(color, dtype=np.uint8)


def draw_landmarks_on_image(
    image: np.ndarray,
    landmarks: np.ndarray,
    color: Tuple[int, int, int] = (0, 255, 0),
    radius: int = 3,
    thickness: int = -1,
) -> np.ndarray:
    """
    Draw 5-point landmarks on image.
    
    Args:
        image: Input image (H, W, 3) in RGB format
        landmarks: Landmarks in original image coordinates (5, 2)
        color: RGB color for points (default: green)
        radius: Radius of landmark circles
        thickness: Thickness of circle (-1 for filled)
    
    Returns:
        Image with landmarks drawn
    """
    image_with_landmarks = image.copy()
    
    # Draw each landmark
    landmark_names = [
        "Left Eye",
        "Right Eye",
        "Nose",
        "Left Mouth",
        "Right Mouth"
    ]
    
    for i, (x, y) in enumerate(landmarks):
        x, y = int(round(x)), int(round(y))
        _draw_circle_numpy(image_with_landmarks, (x, y), radius, color, thickness)

    return image_with_landmarks


def draw_landmarks_normalized(
    image: np.ndarray,
    landmarks_normalized: np.ndarray,
    color: Tuple[int, int, int] = (0, 255, 0),
    radius: int = 3,
    thickness: int = -1,
) -> np.ndarray:
    """
    Draw landmarks on image where landmarks are normalized to [0, 1].
    
    Args:
        image: Input image (H, W, 3) in RGB format
        landmarks_normalized: Landmarks in [0, 1] range (10, 2)
        color: RGB color for points
        radius: Radius of landmark circles
        thickness: Thickness of circle
    
    Returns:
        Image with landmarks drawn
    """
    h, w = image.shape[:2]
    
    # Denormalize landmarks
    landmarks = landmarks_normalized.copy()
    landmarks[:, 0] *= w
    landmarks[:, 1] *= h
    
    return draw_landmarks_on_image(image, landmarks, color, radius, thickness)


def visualize_batch(
    images: torch.Tensor,
    landmarks: torch.Tensor,
    num_samples: int = 4,
    figsize: Tuple[int, int] = (12, 8),
) -> None:
    """
    Visualize a batch of images with landmarks.
    
    Args:
        images: Batch of images (B, 3, H, W) in [0, 1] range, RGB format
        landmarks: Batch of landmarks (B, 5, 2) in [0, 1] range
        num_samples: Number of samples to display
        figsize: Figure size for matplotlib
    """
    num_samples = min(num_samples, len(images))
    
    fig, axes = plt.subplots(2, (num_samples + 1) // 2, figsize=figsize)
    if num_samples == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for i in range(num_samples):
        # Get image and landmarks
        img = images[i].cpu().numpy()  # (3, H, W) in [0, 1]
        lmk = landmarks[i].cpu().numpy()  # (10, 2) in [0, 1]
        
        # Convert image to HWC format
        img = np.transpose(img, (1, 2, 0))  # (H, W, 3)
        img = (img * 255).astype(np.uint8)  # Convert to 0-255
        
        # Draw landmarks
        img_with_lmk = draw_landmarks_normalized(img, lmk)
        
        # Display
        axes[i].imshow(img_with_lmk)
        axes[i].set_title(f"Sample {i+1}")
        axes[i].axis("off")
    
    # Hide unused axes
    for i in range(num_samples, len(axes)):
        axes[i].axis("off")
    
    plt.tight_layout()
    plt.show()


def save_sample_visualization(
    output_path: str | Path,
    images: torch.Tensor,
    landmarks: torch.Tensor,
    num_samples: int = 4,
) -> None:
    """
    Save a visualization of batch samples to file.
    
    Args:
        output_path: Path to save visualization image
        images: Batch of images (B, 3, H, W) in [0, 1] range
        landmarks: Batch of landmarks (B, 5, 2) in [0, 1] range
        num_samples: Number of samples to save
    """
    num_samples = min(num_samples, len(images))
    
    fig, axes = plt.subplots(2, (num_samples + 1) // 2, figsize=(12, 8))
    if num_samples == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for i in range(num_samples):
        img = images[i].cpu().numpy()
        lmk = landmarks[i].cpu().numpy()
        
        img = np.transpose(img, (1, 2, 0))
        img = (img * 255).astype(np.uint8)
        
        img_with_lmk = draw_landmarks_normalized(img, lmk)
        
        axes[i].imshow(img_with_lmk)
        axes[i].set_title(f"Sample {i+1}")
        axes[i].axis("off")
    
    for i in range(num_samples, len(axes)):
        axes[i].axis("off")
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    plt.close()
    
    print(f"Visualization saved to {output_path}")


def print_landmarks_info(landmarks: np.ndarray) -> None:
    """Print statistics about landmarks."""
    landmark_names = [
        "Left Eye X", "Left Eye Y",
        "Right Eye X", "Right Eye Y",
        "Nose X", "Nose Y",
        "Left Mouth X", "Left Mouth Y",
        "Right Mouth X", "Right Mouth Y"
    ]
    
    print("\nLandmark Statistics:")
    print("-" * 50)
    for i in range(5):
        for j in range(2):
            coord_name = "X" if j == 0 else "Y"
            landmark_names_short = ["Left Eye", "Right Eye", "Nose", "Left Mouth", "Right Mouth"]
            name = f"{landmark_names_short[i]} {coord_name}"
            print(f"{name:20s} - Min: {landmarks[:, i, j].min():.2f}, "
                  f"Max: {landmarks[:, i, j].max():.2f}")
