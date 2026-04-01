#!/usr/bin/env python
"""
Quick runner for train_marks training module.

Usage:
    python scripts/run_train.py
    python scripts/run_train.py --config configs/training_config.yaml
"""

import sys
from pathlib import Path
import argparse

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from landmarks.train_marks import train_model


def main():
    parser = argparse.ArgumentParser(description='Run landmark detection training')
    parser.add_argument(
        '--config',
        type=str,
        default='configs/training_config.yaml',
        help='Path to training configuration YAML file (default: configs/training_config.yaml)',
    )
    
    args = parser.parse_args()
    
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)
    
    print(f"Starting training with config: {config_path}\n")
    train_model(str(config_path))


if __name__ == '__main__':
    main()
