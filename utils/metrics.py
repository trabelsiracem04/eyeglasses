import torch
import numpy as np


def compute_mse(predictions, targets):
    """
    Compute Mean Squared Error (MSE) - training loss.
    
    Args:
        predictions: [B, 10] predicted landmark coordinates
        targets: [B, 10] ground truth landmark coordinates
    
    Returns:
        mse: Scalar MSE loss
    """
    return torch.mean((predictions - targets) ** 2)


def compute_mae(predictions, targets):
    """
    Compute Mean Absolute Error (MAE).
    
    Args:
        predictions: [B, 10] predicted landmark coordinates
        targets: [B, 10] ground truth landmark coordinates
    
    Returns:
        mae: Scalar MAE
    """
    return torch.mean(torch.abs(predictions - targets))


def compute_nme(predictions, targets, inter_ocular_distance=None):
    """
    Compute Normalized Mean Error (NME).
    
    NME is computed as: MAE / inter_ocular_distance * 100
    If inter_ocular_distance is not provided, uses distance between eyes as normalization.
    
    Args:
        predictions: [B, 10] predicted landmark coordinates
        targets: [B, 10] ground truth landmark coordinates
        inter_ocular_distance: Normalization factor. If None, computed from target landmarks.
    
    Returns:
        nme: Scalar NME (percentage)
    """
    mae = compute_mae(predictions, targets)
    
    if inter_ocular_distance is None:
        # Compute inter-ocular distance from target landmarks
        # Landmarks: [left_eye, right_eye, nose, left_mouth, right_mouth]
        # Reshape [B, 10] → [B, 5, 2]
        targets_reshaped = targets.view(targets.size(0), 5, 2)
        left_eye = targets_reshaped[:, 0, :]  # [B, 2]
        right_eye = targets_reshaped[:, 1, :]  # [B, 2]
        
        inter_ocular_distance = torch.sqrt(
            torch.sum((left_eye - right_eye) ** 2, dim=1)
        )  # [B]
        inter_ocular_distance = torch.mean(inter_ocular_distance)
    
    nme = (mae / inter_ocular_distance) * 100
    return nme


def compute_per_landmark_errors(predictions, targets):
    """
    Compute per-landmark errors (MAE for each landmark).
    
    Args:
        predictions: [B, 10] predicted landmark coordinates
        targets: [B, 10] ground truth landmark coordinates
    
    Returns:
        errors: [5] tensor with MAE for each landmark
    """
    # Reshape [B, 10] → [B, 5, 2]
    pred_reshaped = predictions.view(predictions.size(0), 5, 2)
    targ_reshaped = targets.view(targets.size(0), 5, 2)
    
    # Compute per-landmark error
    landmark_errors = []
    landmark_names = ["Left Eye", "Right Eye", "Nose", "Left Mouth", "Right Mouth"]
    
    for i in range(5):
        error = torch.mean(torch.abs(pred_reshaped[:, i, :] - targ_reshaped[:, i, :]))
        landmark_errors.append(error.item())
    
    return landmark_errors, landmark_names


def compute_auc(predictions, targets, thresholds=None):
    """
    Compute Area Under Curve (AUC) for landmark detection.
    
    AUC measures the proportion of landmarks correctly detected within a threshold.
    Default thresholds: [0.01, 0.02, 0.03, 0.04, 0.05]
    
    Args:
        predictions: [B, 10] predicted landmark coordinates
        targets: [B, 10] ground truth landmark coordinates
        thresholds: List of distance thresholds (default: [0.01, 0.02, 0.03, 0.04, 0.05])
    
    Returns:
        auc: Scalar AUC value (0-1)
        accuracies_by_threshold: Dict mapping threshold to accuracy
    """
    if thresholds is None:
        thresholds = [0.01, 0.02, 0.03, 0.04, 0.05]
    
    # Compute L2 distance for each landmark
    distances = torch.sqrt(torch.sum((predictions - targets) ** 2, dim=1))  # [B]
    
    accuracies_by_threshold = {}
    accuracies = []
    
    for threshold in thresholds:
        accuracy = torch.mean((distances <= threshold).float())
        accuracies_by_threshold[threshold] = accuracy.item()
        accuracies.append(accuracy.item())
    
    # AUC as average accuracy across thresholds
    auc = np.mean(accuracies)
    
    return auc, accuracies_by_threshold


class MetricsTracker:
    """Tracker for accumulating metrics over batches."""
    
    def __init__(self):
        self.mse_list = []
        self.mae_list = []
        self.nme_list = []
        self.per_landmark_errors = None
        self.landmark_names = None
    
    def update(self, predictions, targets):
        """Update metrics with a new batch."""
        mse = compute_mse(predictions, targets)
        mae = compute_mae(predictions, targets)
        nme = compute_nme(predictions, targets)
        per_landmark, names = compute_per_landmark_errors(predictions, targets)
        
        self.mse_list.append(mse.item())
        self.mae_list.append(mae.item())
        self.nme_list.append(nme.item())
        
        if self.per_landmark_errors is None:
            self.per_landmark_errors = [[] for _ in range(5)]
            self.landmark_names = names
        
        for i, error in enumerate(per_landmark):
            self.per_landmark_errors[i].append(error)
    
    def get_summary(self):
        """Get average metrics over all batches."""
        summary = {
            'mse': np.mean(self.mse_list),
            'mae': np.mean(self.mae_list),
            'nme': np.mean(self.nme_list),
        }
        
        # Per-landmark averages
        if self.per_landmark_errors is not None:
            for i, name in enumerate(self.landmark_names):
                summary[f'{name} MAE'] = np.mean(self.per_landmark_errors[i])
        
        return summary
    
    def reset(self):
        """Reset all metrics."""
        self.mse_list = []
        self.mae_list = []
        self.nme_list = []
        self.per_landmark_errors = None
        self.landmark_names = None
