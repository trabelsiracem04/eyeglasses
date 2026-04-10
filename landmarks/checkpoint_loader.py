"""
Checkpoint loader utility for loading trained models and resuming training.

Provides convenient functions to load model checkpoints from disk and restore
model/optimizer state for inference or continued training.
"""

from pathlib import Path
import torch
from landmarks.model import create_model
from landmarks.trainer import LandmarkTrainer


def load_checkpoint_for_inference(checkpoint_path, device=None, num_landmarks=3):
    """
    Load a checkpoint for inference.
    
    Args:
        checkpoint_path: Path to checkpoint file (e.g., 'checkpoints/checkpoint_epoch_010.pth')
        device: torch.device (CPU or CUDA). If None, auto-detects.
        num_landmarks: Number of landmarks in the model (default: 3)
    
    Returns:
        model: Loaded model in evaluation mode
        checkpoint: Full checkpoint dict with metadata
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    # Create model
    model, _ = create_model(device=device, num_landmarks=num_landmarks)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"[OK] Model loaded from {checkpoint_path}")
    print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"  Stage: {checkpoint.get('stage', 'N/A')}")
    print(f"  Best validation loss: {checkpoint.get('best_val_total_loss', 'N/A'):.6f}")
    
    return model, checkpoint


def load_checkpoint_for_training(checkpoint_path, device=None, config=None, num_landmarks=3):
    """
    Load a checkpoint to resume training.
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: torch.device (CPU or CUDA). If None, auto-detects.
        config: Training config dict. If None, uses config from checkpoint.
        num_landmarks: Number of landmarks (default: 3)
    
    Returns:
        model: Loaded model
        trainer: LandmarkTrainer with restored state
        checkpoint: Full checkpoint dict
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Use config from checkpoint if not provided
    if config is None:
        config = checkpoint.get('config', {})
    
    # Create model
    model, _ = create_model(device=device, num_landmarks=num_landmarks)
    
    # Create trainer
    trainer = LandmarkTrainer(model=model, device=device, config=config)
    
    # Restore state
    trainer.load_checkpoint(checkpoint_path)
    
    print(f"[OK] Checkpoint loaded for training: {checkpoint_path}")
    print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"  Stage: {checkpoint.get('stage', 'N/A')}")
    print(f"  Best validation loss: {checkpoint.get('best_val_total_loss', 'N/A'):.6f}")
    
    return model, trainer, checkpoint


def load_best_model(checkpoint_dir='checkpoints', device=None, num_landmarks=3):
    """
    Load the best model (best_model.pth).
    
    Args:
        checkpoint_dir: Directory containing checkpoints (default: 'checkpoints')
        device: torch.device (CPU or CUDA). If None, auto-detects.
        num_landmarks: Number of landmarks (default: 3)
    
    Returns:
        model: Loaded best model in evaluation mode
        checkpoint: Full checkpoint dict
    """
    checkpoint_path = Path(checkpoint_dir) / 'best_model.pth'
    return load_checkpoint_for_inference(checkpoint_path, device=device, num_landmarks=num_landmarks)


def load_epoch_checkpoint(epoch, checkpoint_dir='checkpoints', device=None, num_landmarks=3):
    """
    Load a specific epoch checkpoint.
    
    Args:
        epoch: Epoch number (e.g., 10 for checkpoint_epoch_010.pth)
        checkpoint_dir: Directory containing checkpoints (default: 'checkpoints')
        device: torch.device (CPU or CUDA). If None, auto-detects.
        num_landmarks: Number of landmarks (default: 3)
    
    Returns:
        model: Loaded model in evaluation mode
        checkpoint: Full checkpoint dict
    """
    checkpoint_path = Path(checkpoint_dir) / f'checkpoint_epoch_{epoch:03d}.pth'
    return load_checkpoint_for_inference(checkpoint_path, device=device, num_landmarks=num_landmarks)


def list_checkpoints(checkpoint_dir='checkpoints'):
    """
    List all available checkpoints.
    
    Args:
        checkpoint_dir: Directory containing checkpoints
    
    Returns:
        List of checkpoint paths
    """
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists():
        return []
    
    checkpoints = sorted(checkpoint_dir.glob('*.pth'))
    
    print(f"Available checkpoints in {checkpoint_dir}:")
    for cp in checkpoints:
        checkpoint = torch.load(cp, map_location='cpu')
        epoch = checkpoint.get('epoch', 'N/A')
        stage = checkpoint.get('stage', 'N/A')
        loss = checkpoint.get('best_val_total_loss', 'N/A')
        print(f"  - {cp.name:30} | Epoch: {epoch:3} | Stage: {stage:20} | Loss: {loss}")
    
    return checkpoints


if __name__ == '__main__':
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description='Checkpoint loader utility')
    parser.add_argument('--list', action='store_true', help='List all checkpoints')
    parser.add_argument('--load', type=str, help='Load specific checkpoint (path or epoch number)')
    parser.add_argument('--best', action='store_true', help='Load best model')
    parser.add_argument('--epoch', type=int, help='Load specific epoch checkpoint')
    
    args = parser.parse_args()
    
    if args.list:
        list_checkpoints()
    elif args.best:
        model, checkpoint = load_best_model()
        print("\nModel ready for inference")
    elif args.epoch is not None:
        model, checkpoint = load_epoch_checkpoint(args.epoch)
        print("\nModel ready for inference")
    elif args.load:
        model, checkpoint = load_checkpoint_for_inference(args.load)
        print("\nModel ready for inference")
    else:
        list_checkpoints()
