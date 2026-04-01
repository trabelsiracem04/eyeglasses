from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

# ============================================================================
# Constants & Configuration
# ============================================================================

CELEBA_LANDMARKS_COUNT = 5  # 5 landmark points (each with x,y)
CELEBA_LANDMARK_NAMES = [
    "lefteye_x", "lefteye_y",
    "righteye_x", "righteye_y",
    "nose_x", "nose_y",
    "leftmouth_x", "leftmouth_y",
    "rightmouth_x", "rightmouth_y"
]

# Horizontal flip remapping for 5-point landmarks
# When flipping: left_eye ↔ right_eye, left_mouth ↔ right_mouth, nose stays
# Landmark indices: 0=left_eye, 1=right_eye, 2=nose, 3=left_mouth, 4=right_mouth
FLIP_LANDMARK_INDICES = np.array([1, 0, 2, 4, 3], dtype=np.int64)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Default paths
CELEBA_ROOT = Path("data/celebA_dataset")
IMG_DIR = "img_align_celeba/img_align_celeba"
LANDMARKS_CSV = "list_landmarks_align_celeba.csv"
ATTRIBUTES_CSV = "list_attr_celeba.csv"
EVAL_PARTITION_CSV = "list_eval_partition.csv"


# ============================================================================
# Data Classes
# ============================================================================

@dataclass(frozen=True)
class CelebASample:
    """Represents a single CelebA image-landmark pair."""
    image_path: Path
    landmarks: np.ndarray  # shape: (5, 2) - 5 landmark points with x,y coords
    split: str  # 'train', 'val', or 'test'


# ============================================================================
# CSV Parsing Functions
# ============================================================================

def _load_landmarks_csv(landmarks_csv_path: Path) -> pd.DataFrame:
    """Load landmarks CSV and return as DataFrame."""
    df = pd.read_csv(landmarks_csv_path, index_col=0)
    return df


def _load_attributes_csv(attributes_csv_path: Path) -> pd.DataFrame:
    """Load attributes CSV and return as DataFrame."""
    df = pd.read_csv(attributes_csv_path, index_col=0)
    return df


def _load_eval_partition_csv(eval_partition_csv_path: Path) -> dict:
    """
    Load eval partition CSV.
    Returns dict mapping image_id (str) -> partition (0=train, 1=val, 2=test)
    """
    df = pd.read_csv(eval_partition_csv_path, index_col=0)
    # The CSV has format: image_id,partition
    # Convert to dict: image_id -> 'train'|'val'|'test'
    partition_map = {0: 'train', 1: 'val', 2: 'test'}
    eval_dict = {}
    for image_id, partition_val in df.iloc[:, 0].items():
        eval_dict[image_id] = partition_map[partition_val]
    return eval_dict


def _parse_celeba_landmarks(row: pd.Series) -> np.ndarray:
    """
    Parse a single row from landmarks CSV.
    Returns array of shape (5, 2) with landmark coordinates.
    CelebA provides 10 values (5 points with x,y coordinates).
    """
    landmarks = []
    for name in CELEBA_LANDMARK_NAMES:
        if name in row.index:
            landmarks.append(float(row[name]))
    
    landmarks = np.array(landmarks, dtype=np.float32).reshape(5, 2)
    return landmarks


# ============================================================================
# Image Processing Functions
# ============================================================================

def _letterbox(
    image: np.ndarray,
    landmarks: np.ndarray,
    target_size: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Resize image with unchanged aspect ratio and black padding."""
    target_h, target_w = target_size
    src_h, src_w = image.shape[:2]

    scale = min(target_w / src_w, target_h / src_h)
    resized_w = int(round(src_w * scale))
    resized_h = int(round(src_h * scale))

    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

    pad_x = (target_w - resized_w) // 2
    pad_y = (target_h - resized_h) // 2

    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    canvas[pad_y : pad_y + resized_h, pad_x : pad_x + resized_w] = resized

    transformed_landmarks = landmarks.copy()
    transformed_landmarks[:, 0] = transformed_landmarks[:, 0] * scale + pad_x
    transformed_landmarks[:, 1] = transformed_landmarks[:, 1] * scale + pad_y

    return canvas, transformed_landmarks


def _horizontal_flip(image: np.ndarray, landmarks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Flip image and remap landmark indices to mirrored semantics."""
    flipped_image = cv2.flip(image, 1)
    width = image.shape[1]

    flipped_landmarks = landmarks.copy()
    flipped_landmarks[:, 0] = (width - 1) - flipped_landmarks[:, 0]
    flipped_landmarks = flipped_landmarks[FLIP_LANDMARK_INDICES]

    return flipped_image, flipped_landmarks


def _rotate(
    image: np.ndarray,
    landmarks: np.ndarray,
    angle_deg: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rotate image and landmarks around image center."""
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)

    rotation_matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated_image = cv2.warpAffine(
        image,
        rotation_matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    ones = np.ones((landmarks.shape[0], 1), dtype=np.float32)
    homogenous_points = np.concatenate([landmarks, ones], axis=1)
    rotated_landmarks = (rotation_matrix @ homogenous_points.T).T.astype(np.float32)

    return rotated_image, rotated_landmarks


def _color_jitter(image: np.ndarray) -> np.ndarray:
    """Apply mild brightness/contrast/saturation jitter to improve robustness."""
    image_f = image.astype(np.float32)

    # Contrast + brightness.
    contrast = float(np.random.uniform(0.85, 1.15))
    brightness = float(np.random.uniform(-0.08, 0.08) * 255.0)
    image_f = image_f * contrast + brightness

    # Saturation in HSV space.
    hsv = cv2.cvtColor(np.clip(image_f, 0.0, 255.0).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    saturation = float(np.random.uniform(0.85, 1.15))
    hsv[..., 1] *= saturation
    hsv[..., 1] = np.clip(hsv[..., 1], 0.0, 255.0)
    jittered = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return jittered


# ============================================================================
# Data Collection & Filtering
# ============================================================================

def _collect_celeba_samples(
    celeba_root: Path,
    landmarks_df: pd.DataFrame,
    attributes_df: pd.DataFrame,
    eval_dict: dict,
    subset_size: int | None = None,
    no_eyeglasses_only: bool = True,
) -> List[CelebASample]:
    """
    Collect CelebA samples with filtering and subset selection.
    
    Args:
        celeba_root: Root path to CelebA dataset
        landmarks_df: Landmarks DataFrame
        attributes_df: Attributes DataFrame
        eval_dict: Evaluation partition mapping
        subset_size: Maximum number of samples to collect; None means all
        no_eyeglasses_only: If True, filter to only images without eyeglasses
    
    Returns:
        List of CelebASample objects
    """
    img_dir = celeba_root / IMG_DIR
    samples: List[CelebASample] = []

    # Filter to no eyeglasses if requested
    valid_ids = set(landmarks_df.index)
    if no_eyeglasses_only:
        # Eyeglasses attribute: -1 = no, +1 = yes
        no_glasses_mask = attributes_df["Eyeglasses"] == -1
        no_glasses_ids = set(attributes_df[no_glasses_mask].index)
        valid_ids = valid_ids & no_glasses_ids

    # Convert to sorted list for reproducibility
    valid_ids = sorted(list(valid_ids))

    if subset_size is not None and subset_size <= 0:
        raise ValueError("subset_size must be > 0 or None")

    # Collect all samples unless subset_size is specified
    selected_ids = valid_ids if subset_size is None else valid_ids[:subset_size]
    for image_id in selected_ids:
        image_path = img_dir / f"{image_id}"

        # Verify image exists
        if not image_path.exists():
            continue

        # Get landmarks
        try:
            landmarks = _parse_celeba_landmarks(landmarks_df.loc[image_id])
        except Exception:
            continue

        # Get split
        split = eval_dict.get(image_id, 'train')

        sample = CelebASample(
            image_path=image_path,
            landmarks=landmarks,
            split=split,
        )
        samples.append(sample)

    if not samples:
        raise RuntimeError(
            "No valid CelebA samples found. Check paths and data integrity."
        )

    return samples


# ============================================================================
# Dataset Class
# ============================================================================

class CelebADataset(Dataset[Tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch dataset for 5-point facial landmark detection on CelebA."""

    def __init__(
        self,
        samples: Sequence[CelebASample],
        image_size: int | Tuple[int, int] = 256,
        augment: bool = False,
    ) -> None:
        """
        Initialize CelebADataset.
        
        Args:
            samples: List of CelebASample objects
            image_size: Output image size (int or (height, width) tuple)
            augment: If True, apply augmentations (rotation, flip, brightness)
        """
        self.samples = list(samples)
        
        if isinstance(image_size, int):
            self.target_size = (image_size, image_size)
        else:
            self.target_size = image_size
        
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[index]

        # Load image
        image_bgr = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise RuntimeError(f"Unable to read image: {sample.image_path}")

        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        landmarks = sample.landmarks.copy()

        # Resize with letterbox
        image, landmarks = _letterbox(image, landmarks, self.target_size)

        # Apply augmentations
        if self.augment:
            # Horizontal flip (50% probability)
            if np.random.rand() < 0.5:
                image, landmarks = _horizontal_flip(image, landmarks)

            # Rotation (±12° with moderate probability)
            if np.random.rand() < 0.7:
                angle = float(np.random.uniform(-12.0, 12.0))
                image, landmarks = _rotate(image, landmarks, angle)

            # Color jitter
            image = _color_jitter(image)

        # Clip landmarks to image bounds
        target_h, target_w = image.shape[:2]
        landmarks[:, 0] = np.clip(landmarks[:, 0], 0.0, float(target_w - 1))
        landmarks[:, 1] = np.clip(landmarks[:, 1], 0.0, float(target_h - 1))

        # Normalize landmarks to [0, 1]
        x_denom = float(max(target_w - 1, 1))
        y_denom = float(max(target_h - 1, 1))
        landmarks[:, 0] /= x_denom
        landmarks[:, 1] /= y_denom

        # Convert to tensors
        image_float = image.astype(np.float32) / 255.0
        image_float = (image_float - IMAGENET_MEAN) / IMAGENET_STD
        image_tensor = torch.from_numpy(image_float.transpose(2, 0, 1)).float()
        landmarks_tensor = torch.from_numpy(landmarks).float()

        return image_tensor, landmarks_tensor


# ============================================================================
# DataLoader Factory
# ============================================================================

def get_celeba_dataloaders(
    celeba_root: str | Path = CELEBA_ROOT,
    image_size: int | Tuple[int, int] = 256,
    batch_size: int = 32,
    num_workers: int = 4,
    subset_size: int | None = None,
    no_eyeglasses_only: bool = True,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train/val/test dataloaders for CelebA landmarks.
    
    Args:
        celeba_root: Root path to CelebA dataset
        image_size: Output image size (int or (height, width) tuple)
        batch_size: Batch size for dataloaders (default: 32)
        num_workers: Number of dataloader workers (default: 4)
        subset_size: Maximum number of samples to load; None means all
        no_eyeglasses_only: If True, filter to images without eyeglasses
        train_ratio: Fraction of samples for training (default: 0.7)
        val_ratio: Fraction of samples for validation (default: 0.15)
        test_ratio: Fraction of samples for testing (default: 0.15)
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    celeba_root = Path(celeba_root)
    
    # Load CSVs
    landmarks_df = _load_landmarks_csv(celeba_root / LANDMARKS_CSV)
    attributes_df = _load_attributes_csv(celeba_root / ATTRIBUTES_CSV)
    eval_dict = _load_eval_partition_csv(celeba_root / EVAL_PARTITION_CSV)

    # Collect samples
    all_samples = _collect_celeba_samples(
        celeba_root=celeba_root,
        landmarks_df=landmarks_df,
        attributes_df=attributes_df,
        eval_dict=eval_dict,
        subset_size=subset_size,
        no_eyeglasses_only=no_eyeglasses_only,
    )

    # Validate split ratios
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")
    
    # Randomly shuffle and split samples
    np.random.seed(42)  # For reproducibility
    shuffled_samples = all_samples.copy()
    np.random.shuffle(shuffled_samples)
    
    num_total = len(shuffled_samples)
    num_train = int(np.round(num_total * train_ratio))
    num_val = int(np.round(num_total * val_ratio))
    
    train_samples = shuffled_samples[:num_train]
    val_samples = shuffled_samples[num_train:num_train + num_val]
    test_samples = shuffled_samples[num_train + num_val:]

    # Create datasets
    train_dataset = CelebADataset(
        samples=train_samples,
        image_size=image_size,
        augment=True,
    )
    val_dataset = CelebADataset(
        samples=val_samples,
        image_size=image_size,
        augment=False,
    )
    test_dataset = CelebADataset(
        samples=test_samples,
        image_size=image_size,
        augment=False,
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader


# ============================================================================
# Utility Functions
# ============================================================================

def get_dataset_statistics(
    celeba_root: str | Path = CELEBA_ROOT,
    subset_size: int | None = None,
    no_eyeglasses_only: bool = True,
) -> dict:
    """
    Get statistics about the CelebA dataset.
    
    Returns:
        Dictionary with counts by split and other metadata
    """
    celeba_root = Path(celeba_root)
    
    landmarks_df = _load_landmarks_csv(celeba_root / LANDMARKS_CSV)
    attributes_df = _load_attributes_csv(celeba_root / ATTRIBUTES_CSV)
    eval_dict = _load_eval_partition_csv(celeba_root / EVAL_PARTITION_CSV)

    samples = _collect_celeba_samples(
        celeba_root=celeba_root,
        landmarks_df=landmarks_df,
        attributes_df=attributes_df,
        eval_dict=eval_dict,
        subset_size=subset_size,
        no_eyeglasses_only=no_eyeglasses_only,
    )

    train_count = sum(1 for s in samples if s.split == 'train')
    val_count = sum(1 for s in samples if s.split == 'val')
    test_count = sum(1 for s in samples if s.split == 'test')

    return {
        'total': len(samples),
        'train': train_count,
        'val': val_count,
        'test': test_count,
        'no_eyeglasses_only': no_eyeglasses_only,
        'subset_size_requested': subset_size,
    }
