import torch
import torch.nn as nn
import torchvision.models as models


class LandmarkDetectionNet(nn.Module):
    """
    ResNet18 backbone + custom 3-layer FC head for facial landmark detection.
    Architecture:
    - Backbone: ResNet18 pretrained on ImageNet (512-dim features)
    - Head: 3-layer FC network
      - FC1: 512 → 256 (ReLU + BatchNorm + Dropout 0.5)
      - FC2: 256 → 128 (ReLU + BatchNorm + Dropout 0.3)
      - FC3: 128 → 10 (Linear, no activation - unconstrained regression)
    
    Input: [B, 3, 256, 256] normalized images [0, 1]
    Output: [B, 10] normalized landmark coordinates [0, 1]
    """
    
    def __init__(self, num_landmarks=5):
        super(LandmarkDetectionNet, self).__init__()
        
        self.num_landmarks = num_landmarks
        self.num_outputs = num_landmarks * 2  # x, y for each landmark
        
        # ResNet18 backbone
        resnet18 = models.resnet18(pretrained=True)
        self.backbone = nn.Sequential(*list(resnet18.children())[:-1])  # Remove final FC layer
        self.backbone_out_features = 512
        
        # Custom FC head
        self.head = nn.Sequential(
            # FC1: 512 → 256
            nn.Linear(self.backbone_out_features, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(0.5),
            
            # FC2: 256 → 128
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),
            
            # FC3: 128 → 10 (NO activation for unconstrained regression)
            nn.Linear(128, self.num_outputs)
        )
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: [B, 3, 256, 256] tensor
        
        Returns:
            landmarks: [B, 10] tensor of normalized coordinates
        """
        # Backbone: [B, 3, 256, 256] → [B, 512, 1, 1]
        features = self.backbone(x)
        
        # Flatten: [B, 512, 1, 1] → [B, 512]
        features = features.view(features.size(0), -1)
        
        # Head: [B, 512] → [B, 10]
        landmarks = self.head(features)
        
        return landmarks


def create_model(device=None, num_landmarks=5):
    """
    Factory function to create and initialize the model.
    
    Args:
        device: torch.device (CPU or CUDA). If None, auto-detects CUDA.
        num_landmarks: Number of landmarks to detect (default 5)
    
    Returns:
        model: LandmarkDetectionNet on specified device
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = LandmarkDetectionNet(num_landmarks=num_landmarks)
    model = model.to(device)
    
    return model, device


def count_parameters(model):
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
