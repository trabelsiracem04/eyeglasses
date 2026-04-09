"""
Training module for facial landmark detection.

Provides the main training pipeline that loads configuration, prepares data,
creates model, and trains for specified epochs.
"""

from pathlib import Path
import yaml
import torch

from landmarks.model import create_model, count_parameters
from landmarks.celeba_data_loader import get_celeba_dataloaders, get_dataset_statistics
from landmarks.trainer import LandmarkTrainer


def load_config(config_path):
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to training configuration YAML file
    
    Returns:
        config: Dictionary with training configuration
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def train_model(config_path):
    """
    Main training pipeline.
    
    Args:
        config_path: Path to training configuration YAML file
    """
    print("=" * 80)
    print("LANDMARK DETECTION TRAINING")
    print("=" * 80)
    
    # Load configuration
    print("\nLoading configuration...")
    config = load_config(config_path)
    print(f"Config loaded from: {config_path}")
    
    # Device detection and GPU setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        torch.backends.cudnn.benchmark = True  # Enable cuDNN auto-tuner for faster convolutions
        print("GPU optimization enabled (cuDNN benchmark=True)")
    else:
        print("WARNING: No GPU detected. Training will be slow. Install CUDA for GPU support.")
    
    # Data loading
    print("\nLoading CelebA dataset...")
    dataset_root = Path(config['paths']['dataset_root'])

    train_loader, val_loader, test_loader = get_celeba_dataloaders(
        celeba_root=dataset_root,
        image_size=config['data']['image_size'],
        batch_size=config['training']['batch_size'],
        num_workers=config['device']['num_workers'],
        subset_size=config['data']['subset_size'],
        no_eyeglasses_only=config['data']['filter_eyeglasses'],
        train_ratio=config['data_split']['train'],
        val_ratio=config['data_split']['val'],
        test_ratio=config['data_split']['test'],
    )

    stats = get_dataset_statistics(
        celeba_root=dataset_root,
        subset_size=config['data']['subset_size'],
        no_eyeglasses_only=config['data']['filter_eyeglasses'],
    )

    print(f"Dataset size: {stats['total']}")
    print(f"Split counts (train/val/test): {stats['train']}/{stats['val']}/{stats['test']}")
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Create model
    print("\nCreating model...")
    model, _ = create_model(device=device, num_landmarks=config['model']['num_landmarks'])
    num_trainable = count_parameters(model)
    num_total = sum(p.numel() for p in model.parameters())
    print(f"Model created: LandmarkDetectionNet")
    print(f"Total parameters: {num_total:,}")
    print(f"Trainable parameters: {num_trainable:,}")
    
    # Create trainer
    print("\nInitializing trainer...")
    trainer = LandmarkTrainer(
        model=model,
        device=device,
        config={
            'learning_rate': config['training'].get('learning_rate', 1e-3),
            'weight_decay': config['training']['weight_decay'],
            'checkpoint_dir': config['checkpoint']['save_dir'],
            'heatmap_sigma': config['training'].get('heatmap_sigma', 1.5),
            'heatmap_loss_weight': config['training'].get('heatmap_loss_weight', 1.0),
            'coord_loss_weight': config['training'].get('coord_loss_weight', 0.25),
            'grad_clip_norm': config['training'].get('grad_clip_norm', 1.0),
            'pck_threshold': config['training'].get('pck_threshold', 0.05),
            'mixed_precision': config['training'].get('mixed_precision', True),
            'stages': config['training'].get('stages'),
            'early_stopping': config.get('early_stopping', {'enabled': True, 'patience': 10, 'min_delta': 0.0001}),
        }
    )
    
    # Train
    print("\nStarting training...")
    print("=" * 80)
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=config['training']['num_epochs']
    )
    
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
