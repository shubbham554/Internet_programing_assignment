"""
Transfer learning models: ResNet-50, EfficientNet-B0 for student engagement classification.
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class ResNetModel(nn.Module):
    """
    ResNet-based model for transfer learning.
    Supports fine-tuning with layer unfreezing.
    """
    
    def __init__(
        self,
        num_classes: int = 4,
        pretrained: bool = True,
        freeze_backbone: bool = True,
        dropout_rate: float = 0.5,
        resnet_type: str = "resnet50",
    ):
        """
        Initialize ResNet model.
        
        Args:
            num_classes: Number of output classes
            pretrained: Whether to use pretrained weights
            freeze_backbone: Whether to freeze backbone initially
            dropout_rate: Dropout rate for FC layers
            resnet_type: Type of ResNet ("resnet50", "resnet101", etc.)
        """
        super(ResNetModel, self).__init__()
        
        self.num_classes = num_classes
        self.freeze_backbone = freeze_backbone
        
        # Load pretrained ResNet
        if resnet_type == "resnet50":
            backbone = models.resnet50(pretrained=pretrained)
        elif resnet_type == "resnet101":
            backbone = models.resnet101(pretrained=pretrained)
        elif resnet_type == "resnet152":
            backbone = models.resnet152(pretrained=pretrained)
        else:
            raise ValueError(f"Unknown ResNet type: {resnet_type}")
        
        # Remove final fully connected layer
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        
        # Get feature dimension
        feature_dim = backbone.fc.in_features
        
        # Add custom classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes),
        )
        
        # Freeze backbone if specified
        if freeze_backbone:
            self._freeze_backbone()
        
        logger.info(f"Initialized {resnet_type} with {num_classes} classes, "
                   f"pretrained={pretrained}, freeze_backbone={freeze_backbone}")
    
    def _freeze_backbone(self):
        """Freeze backbone parameters."""
        for param in self.features.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze backbone parameters."""
        for param in self.features.parameters():
            param.requires_grad = True
    
    def freeze_layers(self, num_layers: int):
        """
        Freeze first num_layers of the backbone.
        
        Args:
            num_layers: Number of layers to freeze from the beginning
        """
        layers = list(self.features.children())
        for layer in layers[:num_layers]:
            for param in layer.parameters():
                param.requires_grad = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


class EfficientNetModel(nn.Module):
    """
    EfficientNet-based model for transfer learning.
    """
    
    def __init__(
        self,
        num_classes: int = 4,
        pretrained: bool = True,
        freeze_backbone: bool = True,
        dropout_rate: float = 0.5,
        version: str = "b0",
    ):
        """
        Initialize EfficientNet model.
        
        Args:
            num_classes: Number of output classes
            pretrained: Whether to use pretrained weights
            freeze_backbone: Whether to freeze backbone initially
            dropout_rate: Dropout rate
            version: EfficientNet version ("b0"-"b7")
        """
        super(EfficientNetModel, self).__init__()
        
        self.num_classes = num_classes
        self.freeze_backbone = freeze_backbone
        
        # Load pretrained EfficientNet
        model_name = f"efficientnet_{version}"
        if hasattr(models, model_name):
            backbone = getattr(models, model_name)(pretrained=pretrained)
        else:
            raise ValueError(f"Unknown EfficientNet version: {version}")
        
        # Remove final fully connected layer
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        
        # Get feature dimension
        feature_dim = backbone.classifier[1].in_features
        
        # Add custom classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes),
        )
        
        # Freeze backbone if specified
        if freeze_backbone:
            self._freeze_backbone()
        
        logger.info(f"Initialized EfficientNet-{version} with {num_classes} classes, "
                   f"pretrained={pretrained}, freeze_backbone={freeze_backbone}")
    
    def _freeze_backbone(self):
        """Freeze backbone parameters."""
        for param in self.features.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze backbone parameters."""
        for param in self.features.parameters():
            param.requires_grad = True
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def create_resnet(
    num_classes: int = 4,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    dropout_rate: float = 0.5,
) -> ResNetModel:
    """Create ResNet-50 model."""
    model = ResNetModel(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
        dropout_rate=dropout_rate,
        resnet_type="resnet50",
    )
    return model


def create_efficientnet(
    num_classes: int = 4,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    dropout_rate: float = 0.5,
) -> EfficientNetModel:
    """Create EfficientNet-B0 model."""
    model = EfficientNetModel(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
        dropout_rate=dropout_rate,
        version="b0",
    )
    return model
