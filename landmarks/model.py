import torch
import torch.nn as nn
import torchvision.models as models
import warnings


def generate_gaussian_heatmaps(landmarks, H, W, sigma=1.5):
    """Generate Gaussian heatmap targets from normalized landmark coordinates."""
    batch_size, num_landmarks, _ = landmarks.shape
    sigma = float(max(sigma, 1e-4))
    ys = torch.linspace(0.0, float(H - 1), steps=H, device=landmarks.device, dtype=landmarks.dtype)
    xs = torch.linspace(0.0, float(W - 1), steps=W, device=landmarks.device, dtype=landmarks.dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
    grid_y = grid_y.view(1, 1, H, W)
    grid_x = grid_x.view(1, 1, H, W)

    x = landmarks[..., 0].clamp(0.0, 1.0) * (W - 1)
    y = landmarks[..., 1].clamp(0.0, 1.0) * (H - 1)
    x = x.view(batch_size, num_landmarks, 1, 1)
    y = y.view(batch_size, num_landmarks, 1, 1)

    dist2 = (grid_x - x) ** 2 + (grid_y - y) ** 2
    return torch.exp(-dist2 / (2.0 * sigma * sigma))


class LandmarkDetectionNet(nn.Module):
    """
    ResNet18 backbone + convolutional heatmap head for facial landmark detection.

    Key ideas:
    - Keep spatial maps (avoid global pooling + early flattening).
    - Predict per-landmark heatmaps.
    - Recover normalized coordinates using differentiable soft-argmax.

    Input: [B, 3, H, W] ImageNet-normalized images
           mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225]
    Output:
    - coords: [B, num_landmarks * 2], normalized to [0, 1]
    - heatmaps (optional): [B, num_landmarks, h, w]
    """
    
    def __init__(self, num_landmarks=5, softmax_temperature=12.0):
        super(LandmarkDetectionNet, self).__init__()

        self.num_landmarks = num_landmarks
        self.num_outputs = num_landmarks * 2
        self.softmax_temperature = softmax_temperature
        if self.softmax_temperature < 5.0:
            warnings.warn("softmax_temperature < 5.0 may produce blurry coordinate estimates.")
        if self.softmax_temperature > 20.0:
            warnings.warn("softmax_temperature > 20.0 may cause vanishing gradients.")

        # ResNet18 backbone (ImageNet pretrained).
        resnet18 = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        # Preserve spatial detail and keep higher resolution in layer4 by setting stride=1.
        resnet18.layer4[0].conv1.stride = (1, 1)
        resnet18.layer4[0].downsample[0].stride = (1, 1)
        resnet18.layer4[0].conv2.stride = (1, 1)

        self.backbone = nn.Sequential(
            resnet18.conv1,
            resnet18.bn1,
            resnet18.relu,
            resnet18.layer1,
            resnet18.layer2,
            resnet18.layer3,
            resnet18.layer4,
        )
        self.backbone_out_features = 512

        # Convolutional heatmap head. No dropout: spatial regression is better
        # stabilized by augmentation, weight decay, and smooth heatmap targets.
        self.heatmap_head = nn.Sequential(
            nn.Conv2d(self.backbone_out_features, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, self.num_landmarks, kernel_size=1, padding=0),
        )

    def _make_coordinate_grid(self, height, width, device, dtype):
        """Create flattened normalized coordinate grid in [0, 1]."""
        ys = torch.linspace(0.0, 1.0, steps=height, device=device, dtype=dtype)
        xs = torch.linspace(0.0, 1.0, steps=width, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
        return grid_x.reshape(-1), grid_y.reshape(-1)

    def soft_argmax2d(self, heatmaps):
        """
        Differentiable coordinate extraction from landmark heatmaps.

        Args:
            heatmaps: [B, K, H, W]

        Returns:
            coords: [B, K, 2] where each point is (x, y) in [0, 1]
        """
        batch_size, num_landmarks, height, width = heatmaps.shape
        flat = heatmaps.view(batch_size, num_landmarks, -1)
        flat = flat - flat.max(dim=-1, keepdim=True).values
        probs = torch.softmax(flat * self.softmax_temperature, dim=-1)

        x_grid, y_grid = self._make_coordinate_grid(height, width, heatmaps.device, heatmaps.dtype)
        exp_x = torch.sum(probs * x_grid.view(1, 1, -1), dim=-1)
        exp_y = torch.sum(probs * y_grid.view(1, 1, -1), dim=-1)

        return torch.stack([exp_x, exp_y], dim=-1)

    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self, from_layer=1):
        # FIX 5
        from_layer = max(1, min(4, int(from_layer)))
        for param in self.backbone.parameters():
            param.requires_grad = False

        layer_indices = {1: 3, 2: 4, 3: 5, 4: 6}
        for layer_id in range(from_layer, 5):
            block = self.backbone[layer_indices[layer_id]]
            for param in block.parameters():
                param.requires_grad = True

    def forward(self, x, return_heatmaps=False):
        """
        Forward pass.

        Args:
            x: [B, 3, H, W] tensor
            return_heatmaps: whether to return raw heatmaps

        Returns:
            landmarks: [B, num_landmarks * 2] normalized coordinates
            heatmaps (optional): [B, num_landmarks, h, w]
        """
        # Backbone features keep spatial resolution (h, w > 1).
        features = self.backbone(x)

        # Heatmap prediction: [B, K, h, w]
        heatmaps = self.heatmap_head(features)

        # Differentiable coordinate decoding: [B, K, 2] then flatten to [B, 2K].
        coords = self.soft_argmax2d(heatmaps).view(x.size(0), self.num_outputs)

        if return_heatmaps:
            return coords, heatmaps
        return coords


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
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / Total: {total:,}")  # FIX 6
    return int(trainable)
