import torch
import torch.nn as nn
from pathlib import Path
import json
from utils.metrics import MetricsTracker, compute_mse, compute_mae, compute_nme


class LandmarkTrainer:
    """
    Trainer for landmark detection model.
    
    Handles training loop, validation, checkpointing, and GPU memory management.
    """
    
    def __init__(self, model, device, config):
        """
        Initialize trainer.
        
        Args:
            model: LandmarkDetectionNet model
            device: torch.device (CPU or CUDA)
            config: Dict with training configuration
        """
        self.model = model
        self.device = device
        self.config = config
        
        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config.get('weight_decay', 0.0001)
        )
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Checkpoint directory
        self.checkpoint_dir = Path(config.get('checkpoint_dir', 'checkpoints'))
        self.checkpoint_dir.mkdir(exist_ok=True)
        
        # Training tracking
        self.best_val_loss = float('inf')
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'train_mae': [],
            'val_mae': [],
            'train_nme': [],
            'val_nme': []
        }
    
    def train_epoch(self, train_loader):
        """
        Run one training epoch.
        
        Args:
            train_loader: DataLoader for training data
        
        Returns:
            avg_loss: Average training loss for epoch
        """
        self.model.train()
        metrics = MetricsTracker()
        
        for batch_idx, (images, landmarks) in enumerate(train_loader):
            # Transfer to device
            images = images.to(self.device)
            landmarks = landmarks.to(self.device)
            
            # Forward pass
            predictions = self.model(images)
            
            # Reshape landmarks: [B, 5, 2] → [B, 10]
            landmarks_flat = landmarks.view(landmarks.size(0), -1)
            
            # Compute loss
            loss = self.criterion(predictions, landmarks_flat)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Update metrics
            with torch.no_grad():
                metrics.update(predictions, landmarks_flat)
        
        summary = metrics.get_summary()
        return summary['mse'], summary['mae'], summary['nme']
    
    def validate(self, val_loader):
        """
        Run validation loop.
        
        Args:
            val_loader: DataLoader for validation data
        
        Returns:
            avg_loss: Average validation loss
        """
        self.model.eval()
        metrics = MetricsTracker()
        
        with torch.no_grad():
            for images, landmarks in val_loader:
                # Transfer to device
                images = images.to(self.device)
                landmarks = landmarks.to(self.device)
                
                # Forward pass
                predictions = self.model(images)
                
                # Reshape landmarks: [B, 5, 2] → [B, 10]
                landmarks_flat = landmarks.view(landmarks.size(0), -1)
                
                # Update metrics
                metrics.update(predictions, landmarks_flat)
        
        summary = metrics.get_summary()
        return summary['mse'], summary['mae'], summary['nme']
    
    def save_checkpoint(self, epoch, is_best=False):
        """
        Save model checkpoint.
        
        Args:
            epoch: Current epoch number
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config,
            'history': self.training_history
        }
        
        if is_best:
            checkpoint_path = self.checkpoint_dir / 'best_model.pth'
        else:
            checkpoint_path = self.checkpoint_dir / f'checkpoint_epoch_{epoch:03d}.pth'
        
        torch.save(checkpoint, checkpoint_path)
    
    def load_checkpoint(self, checkpoint_path):
        """
        Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.best_val_loss = checkpoint['best_val_loss']
        self.training_history = checkpoint['history']
    
    def train(self, train_loader, val_loader, num_epochs):
        """
        Main training loop.
        
        Args:
            train_loader: DataLoader for training data
            val_loader: DataLoader for validation data
            num_epochs: Number of epochs to train
        """
        print(f"Training on device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
        print(f"Training for {num_epochs} epochs")
        print("-" * 80)
        
        for epoch in range(num_epochs):
            # Train
            train_loss, train_mae, train_nme = self.train_epoch(train_loader)
            
            # Validate
            val_loss, val_mae, val_nme = self.validate(val_loader)
            
            # Update history
            self.training_history['train_loss'].append(train_loss)
            self.training_history['val_loss'].append(val_loss)
            self.training_history['train_mae'].append(train_mae)
            self.training_history['val_mae'].append(val_mae)
            self.training_history['train_nme'].append(train_nme)
            self.training_history['val_nme'].append(val_nme)
            
            # Print metrics
            print(f"Epoch {epoch+1:2d}/{num_epochs} | "
                  f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | "
                  f"Train MAE: {train_mae:.6f} | Val MAE: {val_mae:.6f} | "
                  f"Train NME: {train_nme:.2f}% | Val NME: {val_nme:.2f}%")
            
            # Save checkpoint if best model
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                print(f"  → New best model! (Val Loss: {val_loss:.6f})")
                self.save_checkpoint(epoch, is_best=True)
        
        print("-" * 80)
        print(f"Training complete. Best model saved to {self.checkpoint_dir / 'best_model.pth'}")
        
        # Save training history
        history_path = self.checkpoint_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f, indent=2)
        print(f"Training history saved to {history_path}")
    
    def get_training_history(self):
        """Get training history."""
        return self.training_history
