"""
Baseline CNN models for KPMP kidney biopsy classification
Supports ResNet, EfficientNet, and custom architectures
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Optional


class KPMPClassifier(nn.Module):
    """
    Baseline classifier for KPMP kidney biopsy patches
    
    Supports multiple backbone architectures:
    - ResNet (resnet18, resnet34, resnet50, resnet101)
    - EfficientNet (efficientnet_b0 to efficientnet_b7)
    - DenseNet (densenet121, densenet161)
    """
    
    def __init__(
        self,
        num_classes: int = 4,
        backbone: str = 'densenet121',
        pretrained: bool = True,
        dropout: float = 0.6
    ):
        """
        Args:
            num_classes: Number of output classes (4 for KPMP)
            backbone: Model architecture name
            pretrained: Use ImageNet pretrained weights
            dropout: Dropout probability before final layer (increased to 0.6)
        """
        super().__init__()
        
        self.num_classes = num_classes
        self.backbone_name = backbone
        
        # Build backbone
        if 'resnet' in backbone:
            self.backbone = self._build_resnet(backbone, pretrained)
            feature_dim = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()  # Remove original FC layer
            
        elif 'efficientnet' in backbone:
            self.backbone = self._build_efficientnet(backbone, pretrained)
            feature_dim = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()
            
        elif 'densenet' in backbone:
            self.backbone = self._build_densenet(backbone, pretrained)
            feature_dim = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Identity()
            
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        
        # Classification head with higher dropout
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feature_dim, num_classes)
        )
        
        print(f"\n{'='*60}")
        print(f"Model: {backbone}")
        print(f"{'='*60}")
        print(f"Pretrained: {pretrained}")
        print(f"Feature dimension: {feature_dim}")
        print(f"Number of classes: {num_classes}")
        print(f"Dropout: {dropout}")
        print(f"{'='*60}\n")
    
    def _build_resnet(self, name: str, pretrained: bool):
        """Build ResNet backbone"""
        if name == 'resnet18':
            return models.resnet18(pretrained=pretrained)
        elif name == 'resnet34':
            return models.resnet34(pretrained=pretrained)
        elif name == 'resnet50':
            return models.resnet50(pretrained=pretrained)
        elif name == 'resnet101':
            return models.resnet101(pretrained=pretrained)
        else:
            raise ValueError(f"Unknown ResNet variant: {name}")
    
    def _build_efficientnet(self, name: str, pretrained: bool):
        """Build EfficientNet backbone"""
        # Map name to torchvision function
        efficientnet_variants = {
            'efficientnet_b0': models.efficientnet_b0,
            'efficientnet_b1': models.efficientnet_b1,
            'efficientnet_b2': models.efficientnet_b2,
            'efficientnet_b3': models.efficientnet_b3,
            'efficientnet_b4': models.efficientnet_b4,
            'efficientnet_b5': models.efficientnet_b5,
            'efficientnet_b6': models.efficientnet_b6,
            'efficientnet_b7': models.efficientnet_b7,
        }
        
        if name in efficientnet_variants:
            return efficientnet_variants[name](pretrained=pretrained)
        else:
            raise ValueError(f"Unknown EfficientNet variant: {name}")
    
    def _build_densenet(self, name: str, pretrained: bool):
        """Build DenseNet backbone"""
        if name == 'densenet121':
            return models.densenet121(pretrained=pretrained)
        elif name == 'densenet161':
            return models.densenet161(pretrained=pretrained)
        elif name == 'densenet169':
            return models.densenet169(pretrained=pretrained)
        elif name == 'densenet201':
            return models.densenet201(pretrained=pretrained)
        else:
            raise ValueError(f"Unknown DenseNet variant: {name}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
        
        Returns:
            logits: Output logits of shape (B, num_classes)
        """
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features before classification layer
        Useful for visualization and analysis
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
        
        Returns:
            features: Feature tensor of shape (B, feature_dim)
        """
        return self.backbone(x)
    
    def count_parameters(self) -> dict:
        """Count trainable and total parameters"""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total': total,
            'trainable': trainable,
            'frozen': total - trainable
        }


def create_model(
    num_classes: int = 4,
    backbone: str = 'resnet50',
    pretrained: bool = True,
    dropout: float = 0.5,
    device: Optional[str] = None
) -> KPMPClassifier:
    """
    Factory function to create and initialize model
    
    Args:
        num_classes: Number of output classes
        backbone: Model architecture
        pretrained: Use pretrained weights
        dropout: Dropout probability
        device: Device to move model to
    
    Returns:
        Initialized model
    """
    model = KPMPClassifier(
        num_classes=num_classes,
        backbone=backbone,
        pretrained=pretrained,
        dropout=dropout
    )
    
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    model = model.to(device)
    
    # Print parameter count
    params = model.count_parameters()
    print(f"Model parameters:")
    print(f"  Total: {params['total']:,}")
    print(f"  Trainable: {params['trainable']:,}")
    print(f"  Frozen: {params['frozen']:,}")
    print()
    
    return model


if __name__ == '__main__':
    # Test model creation
    print("Testing model creation...")
    
    # Test different backbones
    backbones = ['resnet50', 'efficientnet_b0', 'densenet121']
    
    for backbone in backbones:
        print(f"\nTesting {backbone}...")
        model = create_model(
            num_classes=4,
            backbone=backbone,
            pretrained=True,
            device='cpu'
        )
        
        # Test forward pass
        x = torch.randn(2, 3, 256, 256)
        logits = model(x)
        features = model.get_features(x)
        
        print(f"Input shape: {x.shape}")
        print(f"Output shape: {logits.shape}")
        print(f"Feature shape: {features.shape}")
        print(f"✅ {backbone} test passed!\n")
    
    print("✅ All model tests passed!")