"""
Main training script for landmark detection model.

Usage:
    python scripts/train_landmarks.py --config configs/training_config.yaml
"""

import sys
from pathlib import Path
import argparse

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from landmarks.train_marks import train_model


def main():
    """Entry point for training script."""
    parser = argparse.ArgumentParser(description='Train landmark detection model')
    parser.add_argument(
        '--config',
        type=str,
        default='configs/training_config.yaml',
        help='Path to training configuration YAML file'
    )
    
    args = parser.parse_args()
    
    # Verify config file exists
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)
    
    train_model(str(config_path))


if __name__ == '__main__':
    main()

