"""
Vision Transformer (ViT) model for student engagement classification.
"""

import torch
import torch.nn as nn
from torchvision import models
import logging

logger = logging.getLogger(__name__)


class VisionTransformer(nn.Module):
    """
    Vision Transformer model for image classification.
    Based on Dosovitskiy et al. (2020) "An Image is Worth 16x16 Words"
    """
    
    def __init__(
        self,
        num_classes: int = 4,
        pretrained: bool = True,
        freeze_backbone: bool = True,
        dropout_rate: float = 0.1,
    ):
        """
        Initialize Vision Transformer.
        
        Args:
            num_classes: Number of output classes
            pretrained: Whether to use pretrained weights
            freeze_backbone: Whether to freeze backbone initially
            dropout_rate: Dropout rate
        """
        super(VisionTransformer, self).__init__()
        
        self.num_classes = num_classes
        self.freeze_backbone = freeze_backbone
        
        # Load pretrained ViT
        # Using ViT-B/16 from torchvision models
        backbone = models.vision_transformer.vit_b_16(pretrained=pretrained)
        
        # Feature extractor (up to classification head)
        self.features = nn.Sequential(
            backbone.conv_proj,
            backbone.encoder,
        )
        
        # Get hidden dimension
        hidden_dim = backbone.heads.head.in_features
        
        # Custom classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes),
        )
        
        # Store backbone for later use
        self.backbone = backbone
        
        # Freeze backbone if specified
        if freeze_backbone:
            self._freeze_backbone()
        
        logger.info(f"Initialized Vision Transformer with {num_classes} classes, "
                   f"pretrained={pretrained}, freeze_backbone={freeze_backbone}")
    
    def _freeze_backbone(self):
        """Freeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
        
        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        # Reshape and permute image
        x = self._preprocess_input(x)
        
        # Pass through backbone
        x = self.backbone.conv_proj(x)
        x = x.reshape(x.shape[0], -1, x.shape[-1])
        
        # Add class token
        batch_class_token = self.backbone.class_token.expand(x.shape[0], -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)
        
        # Pass through transformer encoder
        x = self.backbone.encoder(x)
        
        # Extract class token
        x = x[:, 0]
        
        # Classification head
        x = self.classifier(x)
        
        return x
    
    def _preprocess_input(self, x: torch.Tensor) -> torch.Tensor:
        """Preprocess input for Vision Transformer."""
        n, c, h, w = x.shape
        p = 16  # patch size
        
        # Reshape to (N, C, num_patches_h, num_patches_w, p, p)
        x = x.reshape(n, c, h // p, p, w // p, p)
        x = x.permute(0, 2, 4, 1, 3, 5)  # (N, num_patches_h, num_patches_w, C, p, p)
        x = x.reshape(n, (h // p) * (w // p), c * p * p)  # (N, num_patches, C*p*p)
        
        return x


def create_vit(
    num_classes: int = 4,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    dropout_rate: float = 0.1,
) -> VisionTransformer:
    """
    Create Vision Transformer model.
    
    Args:
        num_classes: Number of classes
        pretrained: Whether to use pretrained weights
        freeze_backbone: Whether to freeze backbone initially
        dropout_rate: Dropout rate
    
    Returns:
        VisionTransformer model
    """
    model = VisionTransformer(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
        dropout_rate=dropout_rate,
    )
    return model
