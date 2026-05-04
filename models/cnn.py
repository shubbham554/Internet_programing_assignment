"""
Custom CNN architecture for student engagement classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


class CustomCNN(nn.Module):
    """
    Custom Convolutional Neural Network for student engagement classification.
    
    Architecture:
    - Multiple Conv blocks (Conv -> BN -> ReLU -> MaxPool)
    - Global Average Pooling
    - Fully connected layers with dropout
    - Softmax output
    """
    
    def __init__(
        self,
        num_classes: int = 4,
        input_channels: int = 3,
        channels: Optional[List[int]] = None,
        kernel_size: int = 3,
        pool_size: int = 2,
        dropout_rate: float = 0.5,
        batch_norm: bool = True,
    ):
        """
        Initialize Custom CNN.
        
        Args:
            num_classes: Number of output classes
            input_channels: Number of input channels (3 for RGB)
            channels: List of channel sizes for each conv block
            kernel_size: Kernel size for convolutions
            pool_size: Max pooling kernel size
            dropout_rate: Dropout rate
            batch_norm: Whether to use batch normalization
        """
        super(CustomCNN, self).__init__()
        
        if channels is None:
            channels = [3, 32, 64, 128, 256]
        
        self.num_classes = num_classes
        self.channels = channels
        self.dropout_rate = dropout_rate
        
        # Build convolutional blocks
        self.features = nn.ModuleList()
        
        for i in range(len(channels) - 1):
            in_channels = channels[i]
            out_channels = channels[i + 1]
            
            block = self._make_conv_block(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                pool_size=pool_size,
                batch_norm=batch_norm,
            )
            self.features.append(block)
        
        # Global average pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Fully connected layers
        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(channels[-1], 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)
        
        # Initialize weights
        self._init_weights()
    
    def _make_conv_block(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        pool_size: int = 2,
        batch_norm: bool = True,
    ) -> nn.Sequential:
        """Create a convolutional block."""
        padding = kernel_size // 2
        
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding),
        ]
        
        if batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        
        layers.extend([
            nn.ReLU(inplace=True),
            nn.MaxPool2d(pool_size, stride=pool_size),
        ])
        
        return nn.Sequential(*layers)
    
    def _init_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
        
        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        # Feature extraction
        for block in self.features:
            x = block(x)
        
        # Global average pooling
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        x = self.fc3(x)
        
        return x
    
    def get_feature_maps(self, x: torch.Tensor, layer_idx: int = -1) -> torch.Tensor:
        """
        Get intermediate feature maps for visualization.
        
        Args:
            x: Input tensor
            layer_idx: Which layer to extract features from (negative indexing from end)
        
        Returns:
            Feature maps
        """
        for i, block in enumerate(self.features):
            x = block(x)
            if i == len(self.features) + layer_idx:
                return x
        
        return x


def create_custom_cnn(
    num_classes: int = 4,
    dropout_rate: float = 0.5,
) -> CustomCNN:
    """
    Create a custom CNN model.
    
    Args:
        num_classes: Number of classes
        dropout_rate: Dropout rate
    
    Returns:
        CustomCNN model
    """
    model = CustomCNN(
        num_classes=num_classes,
        channels=[3, 32, 64, 128, 256],
        kernel_size=3,
        pool_size=2,
        dropout_rate=dropout_rate,
        batch_norm=True,
    )
    
    logger.info(f"Created CustomCNN with {num_classes} classes")
    return model
