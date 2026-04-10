"""
Integrated inference script using GlassesPipeline.

Detects face + predicts landmarks in a single step.

Usage:
    python scripts/run_pipeline.py --image path/to/photo.jpg
    python scripts/run_pipeline.py --image my_photo.jpg --output result.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.pipeline import GlassesPipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run facial landmark detection pipeline on image"
    )
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/checkpoint_epoch_010.pth",
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="pipeline_result.png",
        help="Path for output visualization",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cpu", "cuda"],
        help="Device to use (default: auto-detect)",
    )
    args = parser.parse_args()

    # Resolve paths
    image_path = Path(args.image)
    if not image_path.is_absolute():
        image_path = PROJECT_ROOT / image_path
    image_path = image_path.resolve()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = PROJECT_ROOT / checkpoint_path
    checkpoint_path = checkpoint_path.resolve()

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    output_path = output_path.resolve()

    # Validation
    if not image_path.exists():
        print(f"ERROR: Input image not found: {image_path}")
        sys.exit(1)

    if not checkpoint_path.exists():
        print(f"ERROR: Checkpoint not found: {checkpoint_path}")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("GLASSES PIPELINE - FACIAL LANDMARK DETECTION")
    print("=" * 60)
    print(f"Image:      {image_path}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Device:     {args.device or 'auto'}")
    print("=" * 60 + "\n")

    # Load image
    print("[*] Loading image...")
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        print(f"ERROR: Could not read image: {image_path}")
        sys.exit(1)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    print(f"[OK] Image loaded: {image_rgb.shape}")

    # Initialize pipeline
    print("\n[*] Initializing pipeline...")
    try:
        pipeline = GlassesPipeline(
            model_checkpoint=checkpoint_path,
            device=args.device,
            target_size=224,
        )
        print("[OK] Pipeline initialized")
    except Exception as e:
        print(f"ERROR: Failed to initialize pipeline: {e}")
        sys.exit(1)

    # Run pipeline
    print("\n[*] Running detection & landmark prediction...")
    try:
        landmarks = pipeline.run(image_bgr)
    except Exception as e:
        print(f"ERROR: Pipeline inference failed: {e}")
        sys.exit(1)

    # Handle result
    if landmarks is None:
        print("[!] No face detected in image")
        return

    print("[OK] Landmarks detected!")
    print("\nDetected Landmarks (in original image coordinates):")
    print("-" * 50)
    for i, (name, (x, y)) in enumerate(zip(pipeline.landmark_names, landmarks)):
        print(f"  {name:10s}: ({x:7.2f}, {y:7.2f})")
    print("-" * 50)

    # Visualize
    print(f"\n[*] Visualizing landmarks...")
    vis = pipeline.visualize(image_rgb, landmarks, output_path=output_path)
    print(f"[OK] Visualization saved: {output_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("SUCCESS - PIPELINE COMPLETE")
    print("=" * 60)
    print(f"Output saved to: {output_path}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
