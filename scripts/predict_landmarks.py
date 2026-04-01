"""
Run landmark prediction on a single image and save visualization.

Usage:
    python scripts/predict_landmarks.py --image path/to/photo.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from landmarks.model import create_model


def letterbox(image: np.ndarray, target_size: tuple[int, int]) -> tuple[np.ndarray, float, int, int]:
    """Resize with unchanged aspect ratio and black padding."""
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
    return canvas, scale, pad_x, pad_y


def preprocess_image(image_rgb: np.ndarray, image_size: int | tuple[int, int]) -> tuple[torch.Tensor, float, int, int, tuple[int, int]]:
    if isinstance(image_size, int):
        target_size = (image_size, image_size)
    else:
        target_size = image_size

    letterboxed, scale, pad_x, pad_y = letterbox(image_rgb, target_size)
    tensor = torch.from_numpy(letterboxed.transpose(2, 0, 1)).float() / 255.0
    tensor = tensor.unsqueeze(0)
    return tensor, scale, pad_x, pad_y, target_size


def load_config(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict landmarks on one image")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--config", type=str, default="configs/training_config.yaml", help="Path to config")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/checkpoint_epoch_010.pth", help="Path to model checkpoint")
    parser.add_argument("--output", type=str, default="prediction_result.png", help="Path for output image")
    args = parser.parse_args()

    image_path = (PROJECT_ROOT / args.image).resolve() if not Path(args.image).is_absolute() else Path(args.image)
    config_path = (PROJECT_ROOT / args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config)
    checkpoint_path = (PROJECT_ROOT / args.checkpoint).resolve() if not Path(args.checkpoint).is_absolute() else Path(args.checkpoint)
    output_path = (PROJECT_ROOT / args.output).resolve() if not Path(args.output).is_absolute() else Path(args.output)

    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    config = load_config(config_path)
    image_size = config["data"]["image_size"]

    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise RuntimeError(f"Could not read image: {image_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    input_tensor, scale, pad_x, pad_y, target_size = preprocess_image(image_rgb, image_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = create_model(device=device, num_landmarks=config["model"].get("num_landmarks", 5))
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        pred = model(input_tensor.to(device)).cpu().numpy().reshape(5, 2)

    target_h, target_w = target_size
    pred[:, 0] = pred[:, 0] * target_w
    pred[:, 1] = pred[:, 1] * target_h

    pred[:, 0] = (pred[:, 0] - pad_x) / scale
    pred[:, 1] = (pred[:, 1] - pad_y) / scale

    h, w = image_rgb.shape[:2]
    pred[:, 0] = np.clip(pred[:, 0], 0, w - 1)
    pred[:, 1] = np.clip(pred[:, 1], 0, h - 1)

    names = ["L-Eye", "R-Eye", "Nose", "L-Mouth", "R-Mouth"]
    vis = image_rgb.copy()
    for i, (x, y) in enumerate(pred):
        xi, yi = int(round(x)), int(round(y))
        cv2.circle(vis, (xi, yi), 4, (0, 255, 0), -1)
        cv2.putText(vis, names[i], (xi + 6, yi - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 0), 1, cv2.LINE_AA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))

    print("Prediction complete")
    print(f"Input image: {image_path}")
    print(f"Output image: {output_path}")
    print("Predicted landmarks (x, y):")
    for n, (x, y) in zip(names, pred):
        print(f"  {n:8s}: ({x:.2f}, {y:.2f})")


if __name__ == "__main__":
    main()
