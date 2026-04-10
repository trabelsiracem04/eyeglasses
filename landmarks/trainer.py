import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast

from landmarks.model import generate_gaussian_heatmaps


class EarlyStopping:
    """
    Early stopping monitor for training.
    
    Monitors validation NME and stops training when improvement plateaus.
    Resets patience counter per stage for fresh stopping criteria.
    """
    
    def __init__(self, patience=10, min_delta=0.0001):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs without improvement before stopping
            min_delta: Minimum change in NME to qualify as an improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_nme = float('inf')
        self.best_epoch = 0
    
    def __call__(self, val_nme, epoch):
        """
        Check if early stopping criteria met.
        
        Args:
            val_nme: Current validation NME
            epoch: Current epoch number
        
        Returns:
            (should_stop, is_best_epoch)
            - should_stop: True if patience exceeded
            - is_best_epoch: True if this is new best NME
        """
        val_nme = float(val_nme)
        is_best_epoch = False
        
        if val_nme < self.best_nme - self.min_delta:
            # New improvement found
            self.best_nme = val_nme
            self.best_epoch = epoch
            self.counter = 0
            is_best_epoch = True
        else:
            # No improvement
            self.counter += 1
        
        should_stop = self.counter >= self.patience
        
        return should_stop, is_best_epoch
    
    def reset_stage(self):
        """Reset patience counter for new stage (keeps best_nme as reference)."""
        self.counter = 0
    
    def get_status(self):
        """Get status string for logging."""
        return f"Best NME: {self.best_nme:.4f}% at epoch {self.best_epoch} | Patience: {self.counter}/{self.patience}"


class LandmarkTrainer:
    """
    Trainer for landmark detection model.

    Handles staged fine-tuning, heatmap + coordinate losses, validation,
    checkpointing, and mixed precision training.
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

        self.checkpoint_dir = Path(config.get('checkpoint_dir', 'checkpoints'))
        self.checkpoint_dir.mkdir(exist_ok=True)

        self.heatmap_sigma = float(config.get('heatmap_sigma', 1.5))
        self.heatmap_loss_weight = float(config.get('heatmap_loss_weight', 1.0))
        self.coord_loss_weight = float(config.get('coord_loss_weight', 0.25))
        self.weight_decay = float(config.get('weight_decay', 0.0001))
        self.grad_clip_norm = float(config.get('grad_clip_norm', 1.0))
        self.pck_threshold = float(config.get('pck_threshold', 0.05))

        use_amp = bool(config.get('mixed_precision', True)) and device.type == 'cuda'
        self.scaler = GradScaler(enabled=use_amp)
        self.amp_enabled = use_amp

        # Loss functions: heatmap MSE + coordinate SmoothL1.
        self.heatmap_criterion = nn.MSELoss()
        self.coord_criterion = nn.SmoothL1Loss(beta=0.02)

        # Stage plan: freeze head warmup -> partial unfreeze -> full fine-tune.
        self.stages = config.get('stages', [
            {
                'name': 'stage1_head_warmup',
                'epochs': 5,
                'freeze_backbone': True,
                'lr_head': 1e-3,
                'lr_backbone': 0.0,
            },
            {
                'name': 'stage2_partial_unfreeze',
                'epochs': 10,
                'from_layer': 3,
                'lr_head': 5e-4,
                'lr_backbone': 1e-4,
            },
            {
                'name': 'stage3_full_finetune',
                'epochs': 20,
                'from_layer': 1,
                'lr_head': 2e-4,
                'lr_backbone': 3e-5,
            },
        ])

        self.optimizer = None
        self.best_val_total_loss = float('inf')
        self.training_history = {
            'train_total_loss': [],
            'val_total_loss': [],
            'train_heatmap_loss': [],
            'val_heatmap_loss': [],
            'train_coord_loss': [],
            'val_coord_loss': [],
            'train_mean_distance': [],
            'val_mean_distance': [],
            'train_pck': [],
            'val_pck': [],
            'train_nme': [],
            'val_nme': [],
            'stage': [],
        }

    def _build_optimizer(self, lr_head, lr_backbone):
        """Build AdamW optimizer with parameter groups for head/backbone."""
        param_groups = []

        head_params = [p for p in self.model.heatmap_head.parameters() if p.requires_grad]
        if head_params:
            param_groups.append({'params': head_params, 'lr': lr_head})

        backbone_params = [p for p in self.model.backbone.parameters() if p.requires_grad]
        if backbone_params and lr_backbone > 0.0:
            param_groups.append({'params': backbone_params, 'lr': lr_backbone})

        if not param_groups:
            raise RuntimeError('No trainable parameters found when building optimizer.')

        self.optimizer = torch.optim.AdamW(param_groups, weight_decay=self.weight_decay)

    def _set_stage(self, stage_cfg):
        """Configure parameter freezing and optimizer for one stage."""
        if stage_cfg.get('freeze_backbone', False):
            self.model.freeze_backbone()
        else:
            from_layer = int(stage_cfg.get('from_layer', 1))
            self.model.unfreeze_backbone(from_layer=from_layer)

        self._build_optimizer(
            lr_head=float(stage_cfg.get('lr_head', 1e-3)),
            lr_backbone=float(stage_cfg.get('lr_backbone', 1e-4)),
        )

    def _compute_losses_and_metrics(self, images, landmarks):
        """Forward pass and compute losses + metrics."""
        coords_pred, pred_heatmaps = self.model(images, return_heatmaps=True)

        heat_h, heat_w = pred_heatmaps.shape[-2:]
        gt_heatmaps = generate_gaussian_heatmaps(
            landmarks=landmarks,
            H=heat_h,
            W=heat_w,
            sigma=self.heatmap_sigma,
        )

        # Keep gt and predictions in same dtype for AMP/non-AMP consistency.
        gt_heatmaps = gt_heatmaps.to(dtype=pred_heatmaps.dtype)

        heatmap_loss = self.heatmap_criterion(pred_heatmaps, gt_heatmaps)

        landmarks_flat = landmarks.view(landmarks.size(0), -1)
        coord_loss = self.coord_criterion(coords_pred, landmarks_flat)

        total_loss = self.heatmap_loss_weight * heatmap_loss + self.coord_loss_weight * coord_loss

        pred_points = coords_pred.view(coords_pred.size(0), -1, 2)
        distances = torch.norm(pred_points - landmarks, dim=-1)
        mean_distance = distances.mean()
        pck = (distances <= self.pck_threshold).float().mean()
        
        # Compute NME (Normalized Mean Error)
        # NME = MAE / inter_ocular_distance * 100
        mae = torch.mean(torch.abs(coords_pred - landmarks_flat))
        landmarks_reshaped = landmarks.view(landmarks.size(0), -1, 2)  # [B, 3, 2]
        left_eye = landmarks_reshaped[:, 0, :]  # [B, 2]
        right_eye = landmarks_reshaped[:, 1, :]  # [B, 2]
        inter_ocular_dist = torch.sqrt(torch.sum((left_eye - right_eye) ** 2, dim=1)).mean()
        nme = (mae / (inter_ocular_dist + 1e-8)) * 100  # Avoid division by zero

        return {
            'total_loss': total_loss,
            'heatmap_loss': heatmap_loss,
            'coord_loss': coord_loss,
            'mean_distance': mean_distance,
            'pck': pck,
            'nme': nme,
        }

    def train_epoch(self, train_loader):
        """Run one training epoch."""
        self.model.train()

        running = {
            'total_loss': 0.0,
            'heatmap_loss': 0.0,
            'coord_loss': 0.0,
            'mean_distance': 0.0,
            'pck': 0.0,
            'nme': 0.0,
        }
        num_batches = 0

        for images, landmarks in train_loader:
            images = images.to(self.device, non_blocking=True)
            landmarks = landmarks.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with autocast(device_type=self.device.type, enabled=self.amp_enabled):
                out = self._compute_losses_and_metrics(images, landmarks)

            self.scaler.scale(out['total_loss']).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            for k in running:
                running[k] += out[k].detach().item()
            num_batches += 1

        for k in running:
            running[k] /= max(num_batches, 1)

        return running

    def validate(self, val_loader):
        """Run validation loop."""
        self.model.eval()

        running = {
            'total_loss': 0.0,
            'heatmap_loss': 0.0,
            'coord_loss': 0.0,
            'mean_distance': 0.0,
            'pck': 0.0,
            'nme': 0.0,
        }
        num_batches = 0

        with torch.no_grad():
            for images, landmarks in val_loader:
                images = images.to(self.device, non_blocking=True)
                landmarks = landmarks.to(self.device, non_blocking=True)

                out = self._compute_losses_and_metrics(images, landmarks)

                for k in running:
                    running[k] += out[k].item()
                num_batches += 1

        for k in running:
            running[k] /= max(num_batches, 1)

        return running

    def save_checkpoint(self, epoch, stage_name, is_best=False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'stage': stage_name,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if self.optimizer is not None else None,
            'best_val_total_loss': self.best_val_total_loss,
            'config': self.config,
            'history': self.training_history,
        }

        if is_best:
            checkpoint_path = self.checkpoint_dir / 'best_model.pth'
        else:
            checkpoint_path = self.checkpoint_dir / f'checkpoint_epoch_{epoch:03d}.pth'

        torch.save(checkpoint, checkpoint_path)

    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        if checkpoint.get('optimizer_state_dict') is not None and self.optimizer is not None:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.best_val_total_loss = checkpoint.get('best_val_total_loss', float('inf'))
        self.training_history = checkpoint.get('history', self.training_history)

    def train(self, train_loader, val_loader, num_epochs=None):
        """Main staged training loop with early stopping."""
        print(f"Training on device: {self.device}")
        print(f"Model parameters (trainable now): {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")

        # Get early stopping config
        early_stop_cfg = self.config.get('early_stopping', {})
        early_stop_enabled = early_stop_cfg.get('enabled', True)
        early_stop_patience = int(early_stop_cfg.get('patience', 10))
        early_stop_min_delta = float(early_stop_cfg.get('min_delta', 0.0001))
        
        if early_stop_enabled:
            print(f"Early stopping: ENABLED (metric=NME, patience={early_stop_patience}, min_delta={early_stop_min_delta})")
        else:
            print("Early stopping: DISABLED")
        print('-' * 100)

        total_planned_epochs = int(sum(int(s.get('epochs', 0)) for s in self.stages))
        if num_epochs is not None:
            total_planned_epochs = int(num_epochs)
        print(f"Planned epochs: {total_planned_epochs}")
        print('-' * 100)

        global_epoch = 0
        for stage_cfg in self.stages:
            stage_name = stage_cfg.get('name', 'stage')
            stage_epochs = int(stage_cfg.get('epochs', 0))
            if stage_epochs <= 0:
                continue

            self._set_stage(stage_cfg)

            print(
                f"Stage: {stage_name} | epochs={stage_epochs} | "
                f"lr_head={stage_cfg.get('lr_head')} | lr_backbone={stage_cfg.get('lr_backbone')}"
            )

            # Initialize early stopping for this stage
            early_stopper = None
            if early_stop_enabled:
                early_stopper = EarlyStopping(patience=early_stop_patience, min_delta=early_stop_min_delta)

            stage_start_epoch = global_epoch + 1
            for _ in range(stage_epochs):
                global_epoch += 1
                train_stats = self.train_epoch(train_loader)
                val_stats = self.validate(val_loader)

                self.training_history['train_total_loss'].append(train_stats['total_loss'])
                self.training_history['val_total_loss'].append(val_stats['total_loss'])
                self.training_history['train_heatmap_loss'].append(train_stats['heatmap_loss'])
                self.training_history['val_heatmap_loss'].append(val_stats['heatmap_loss'])
                self.training_history['train_coord_loss'].append(train_stats['coord_loss'])
                self.training_history['val_coord_loss'].append(val_stats['coord_loss'])
                self.training_history['train_mean_distance'].append(train_stats['mean_distance'])
                self.training_history['val_mean_distance'].append(val_stats['mean_distance'])
                self.training_history['train_pck'].append(train_stats['pck'])
                self.training_history['val_pck'].append(val_stats['pck'])
                self.training_history['train_nme'].append(train_stats['nme'])
                self.training_history['val_nme'].append(val_stats['nme'])
                self.training_history['stage'].append(stage_name)

                # Get early stopping status
                early_stop_status = ""
                if early_stopper is not None:
                    should_stop, is_best = early_stopper(val_stats['nme'], global_epoch)
                    early_stop_status = f" | NME: {val_stats['nme']:.4f}% | {early_stopper.get_status()}"
                    
                    if is_best:
                        self.best_val_total_loss = val_stats['total_loss']
                        self.save_checkpoint(global_epoch, stage_name=stage_name, is_best=True)

                print(
                    f"Epoch {global_epoch:3d} | {stage_name:<24} | "
                    f"Train total: {train_stats['total_loss']:.6f} (h={train_stats['heatmap_loss']:.6f}, c={train_stats['coord_loss']:.6f}) | "
                    f"Val total: {val_stats['total_loss']:.6f} (h={val_stats['heatmap_loss']:.6f}, c={val_stats['coord_loss']:.6f}) | "
                    f"Val dist: {val_stats['mean_distance']:.6f} | Val PCK@{self.pck_threshold:.3f}: {val_stats['pck']:.4f}"
                    f"{early_stop_status}"
                )

                self.save_checkpoint(global_epoch, stage_name=stage_name, is_best=False)

                # Check early stopping
                if early_stopper is not None and should_stop:
                    print(f"✓ Early stopping triggered at epoch {global_epoch}")
                    print(f"✓ Stage {stage_name} stopped early. {early_stopper.get_status()}")
                    break

                if num_epochs is not None and global_epoch >= int(num_epochs):
                    break

            if num_epochs is not None and global_epoch >= int(num_epochs):
                break

        print('-' * 100)
        print(f"Training complete. Best model saved to {self.checkpoint_dir / 'best_model.pth'}")

        history_path = self.checkpoint_dir / 'training_history.json'
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(self.training_history, f, indent=2)
        print(f"Training history saved to {history_path}")

    def get_training_history(self):
        """Get training history."""
        return self.training_history
