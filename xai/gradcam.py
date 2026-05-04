"""
Gradient-weighted Class Activation Mapping (GradCAM) for model interpretability.
Visualizes which regions of an image contribute to model predictions.
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Tuple, Optional, List
import logging

logger = logging.getLogger(__name__)


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for CNN visualization.
    
    Computes class-specific activation maps by:
    1. Computing gradients of class score w.r.t. feature maps
    2. Computing channel-wise importance weights (average gradients)
    3. Generating weighted activation map
    4. Applying ReLU and normalization
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        target_layer: torch.nn.Module,
        device: torch.device = torch.device("cpu"),
    ):
        """
        Initialize GradCAM.
        
        Args:
            model: Target model
            target_layer: Layer to compute activation maps from
            device: Device for computation
        """
        self.model = model
        self.target_layer = target_layer
        self.device = device
        
        # Hooks for capturing activations and gradients
        self.activations = None
        self.gradients = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_backward_hook(self._save_gradient)
        
        logger.info("GradCAM initialized")
    
    def _save_activation(self, module, input, output):
        """Hook to save activations."""
        self.activations = output.detach()
    
    def _save_gradient(self, module, grad_input, grad_output):
        """Hook to save gradients."""
        self.gradients = grad_output[0].detach()
    
    def compute_activation_map(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        smooth: bool = False,
        smooth_iterations: int = 50,
    ) -> np.ndarray:
        """
        Compute GradCAM activation map.
        
        Args:
            input_tensor: Input image tensor (1, C, H, W)
            target_class: Target class for explanation. If None, uses predicted class
            smooth: Whether to apply smoothing
            smooth_iterations: Number of iterations for smoothing
        
        Returns:
            Activation map (H, W)
        """
        self.model.eval()
        
        if smooth:
            return self._compute_smooth_gradcam(
                input_tensor,
                target_class,
                smooth_iterations,
            )
        
        return self._compute_gradcam(input_tensor, target_class)
    
    def _compute_gradcam(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """Standard GradCAM computation."""
        input_tensor = input_tensor.to(self.device).requires_grad_()
        
        # Forward pass
        logits = self.model(input_tensor)
        
        # Get target class
        if target_class is None:
            target_class = logits.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        target_logit = logits[0, target_class]
        target_logit.backward()
        
        # Get activations and gradients
        activations = self.activations
        gradients = self.gradients
        
        # Compute weights
        batch_size, num_channels, h, w = activations.shape
        weights = gradients.mean(dim=(2, 3), keepdim=True)  # (B, C, 1, 1)
        
        # Compute activation map
        activation_map = (activations * weights).sum(dim=1, keepdim=True)  # (B, 1, H, W)
        activation_map = F.relu(activation_map)
        
        # Normalize
        activation_map = activation_map[0, 0]  # (H, W)
        activation_map = self._normalize_map(activation_map.cpu().numpy())
        
        return activation_map
    
    def _compute_smooth_gradcam(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int],
        num_iterations: int,
    ) -> np.ndarray:
        """Compute smoothed GradCAM using noise injection."""
        accumulated_map = np.zeros_like(
            self._compute_gradcam(input_tensor, target_class)
        )
        
        for _ in range(num_iterations):
            # Add random Gaussian noise
            noise = torch.randn_like(input_tensor) * 0.15
            noisy_input = input_tensor + noise
            
            # Compute GradCAM
            activation_map = self._compute_gradcam(noisy_input, target_class)
            accumulated_map += activation_map
        
        # Average
        accumulated_map /= num_iterations
        return accumulated_map
    
    @staticmethod
    def _normalize_map(activation_map: np.ndarray) -> np.ndarray:
        """Normalize activation map to [0, 1]."""
        min_val = activation_map.min()
        max_val = activation_map.max()
        
        if max_val - min_val == 0:
            return np.zeros_like(activation_map)
        
        return (activation_map - min_val) / (max_val - min_val)
    
    def visualize_activation_map(
        self,
        original_image: np.ndarray,
        activation_map: np.ndarray,
        colormap: str = "jet",
        alpha: float = 0.4,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Visualize activation map with original image.
        
        Args:
            original_image: Original image (H, W, 3) in range [0, 255]
            activation_map: Activation map (H, W) in range [0, 1]
            colormap: Colormap for heatmap
            alpha: Transparency of overlay
        
        Returns:
            Tuple of (heatmap, overlaid_image)
        """
        # Resize activation map to match image size
        h, w = original_image.shape[:2]
        activation_map_resized = cv2.resize(activation_map, (w, h))
        
        # Convert activation map to heatmap
        heatmap = cv2.applyColorMap(
            (activation_map_resized * 255).astype(np.uint8),
            getattr(cv2, f"COLORMAP_{colormap.upper()}"),
        )
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Overlay heatmap on original image
        overlay = cv2.addWeighted(
            original_image.astype(np.float32),
            1 - alpha,
            heatmap.astype(np.float32),
            alpha,
            0,
        ).astype(np.uint8)
        
        return heatmap, overlay


class ScoreCAM:
    """
    Score-weighted Class Activation Mapping (ScoreCAM).
    Variant of GradCAM that doesn't use gradients, using activation scores instead.
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        target_layer: torch.nn.Module,
        device: torch.device = torch.device("cpu"),
    ):
        """Initialize ScoreCAM."""
        self.model = model
        self.target_layer = target_layer
        self.device = device
        
        self.activations = None
        self.target_layer.register_forward_hook(self._save_activation)
        
        logger.info("ScoreCAM initialized")
    
    def _save_activation(self, module, input, output):
        """Hook to save activations."""
        self.activations = output.detach()
    
    def compute_activation_map(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Compute ScoreCAM activation map.
        
        Args:
            input_tensor: Input image tensor
            target_class: Target class
        
        Returns:
            Activation map
        """
        self.model.eval()
        
        with torch.no_grad():
            # Forward pass
            input_tensor = input_tensor.to(self.device)
            logits = self.model(input_tensor)
            
            # Get target class
            if target_class is None:
                target_class = logits.argmax(dim=1).item()
            
            # Get activations
            activations = self.activations  # (B, C, H, W)
            batch_size, num_channels, h, w = activations.shape
            
            # Normalize each activation channel
            activations_norm = activations.clone()
            for i in range(num_channels):
                min_val = activations[0, i].min()
                max_val = activations[0, i].max()
                if max_val - min_val > 0:
                    activations_norm[0, i] = (activations[0, i] - min_val) / (max_val - min_val)
            
            # Upsample activations to input size
            activations_up = F.interpolate(
                activations_norm,
                size=input_tensor.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )
            
            # Compute importance weights using score
            weights = torch.zeros(num_channels).to(self.device)
            
            for i in range(num_channels):
                # Mask image with activation
                masked_input = input_tensor * activations_up[0, i:i+1]
                
                # Forward pass with masked input
                masked_logits = self.model(masked_input)
                
                # Get score for target class
                weights[i] = masked_logits[0, target_class]
            
            # Normalize weights
            weights = F.relu(weights)
            weights = weights / (weights.sum() + 1e-8)
            
            # Compute weighted activation map
            activation_map = (activations[0] * weights.view(-1, 1, 1)).sum(dim=0)
            activation_map = activation_map.cpu().numpy()
            
            # Normalize
            min_val = activation_map.min()
            max_val = activation_map.max()
            if max_val - min_val > 0:
                activation_map = (activation_map - min_val) / (max_val - min_val)
            
            return activation_map
