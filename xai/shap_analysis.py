"""
SHAP (SHapley Additive exPlanations) for deep learning model interpretability.
Explains model predictions using cooperative game theory (Shapley values).
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
import shap
from typing import Tuple, List, Optional, Dict
import logging

logger = logging.getLogger(__name__)


class SHAPExplainer:
    """
    SHAP explainer for deep learning models.
    
    Supports two SHAP explainers:
    1. DeepExplainer: More efficient, uses layer-wise relevance propagation
    2. GradientExplainer: Based on gradients, model-agnostic
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device = torch.device("cpu"),
        num_classes: int = 4,
        class_names: Optional[List[str]] = None,
        explainer_type: str = "gradient",
    ):
        """
        Initialize SHAP explainer.
        
        Args:
            model: Target model
            device: Device for computation
            num_classes: Number of classes
            class_names: Names of classes
            explainer_type: "deep" or "gradient"
        """
        self.model = model
        self.device = device
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class {i}" for i in range(num_classes)]
        self.explainer_type = explainer_type
        
        # Prepare model for SHAP
        self.model.eval()
        
        logger.info(f"Initialized SHAP explainer ({explainer_type}) with {num_classes} classes")
    
    def explain_prediction(
        self,
        image: np.ndarray,
        background_samples: Optional[np.ndarray] = None,
        num_samples: int = 100,
        target_class: Optional[int] = None,
    ) -> Dict:
        """
        Generate SHAP explanation for image prediction.
        
        Args:
            image: Input image (H, W, 3) in range [0, 255]
            background_samples: Background samples for masking
            num_samples: Number of samples for SHAP
            target_class: Class to explain
        
        Returns:
            Dictionary with SHAP values and predictions
        """
        # Preprocess image
        image_preprocessed = self._preprocess_image(image)
        image_tensor = torch.from_numpy(image_preprocessed).unsqueeze(0).to(self.device)
        
        # Get prediction
        with torch.no_grad():
            logits = self.model(image_tensor)
            probabilities = F.softmax(logits, dim=1)
        
        pred_class = logits.argmax(dim=1).item()
        if target_class is None:
            target_class = pred_class
        
        # Create background samples
        if background_samples is None:
            background_samples = self._create_background_samples(num_samples)
        
        # Create wrapper function
        def predict_fn(images_batch):
            """Predict function for SHAP."""
            batch = []
            for img in images_batch:
                if img.shape[-1] == 3:  # If (H, W, 3)
                    img_preprocessed = self._preprocess_image(
                        (img * 255).astype(np.uint8) if img.max() <= 1 else img.astype(np.uint8)
                    )
                else:  # If already preprocessed
                    img_preprocessed = img
                
                batch.append(img_preprocessed)
            
            batch_tensor = torch.from_numpy(np.array(batch)).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(batch_tensor)
                probs = F.softmax(outputs, dim=1)
            
            return probs.cpu().numpy()
        
        # Generate SHAP explanations
        if self.explainer_type == "deep":
            explainer = shap.DeepExplainer(self.model, torch.from_numpy(background_samples).to(self.device))
        else:  # gradient
            explainer = shap.GradientExplainer(self.model, torch.from_numpy(background_samples).to(self.device))
        
        # Get SHAP values
        shap_values = explainer.shap_values(image_tensor)
        
        # Process SHAP values
        if isinstance(shap_values, list):
            # Multi-class output
            shap_values_target = shap_values[target_class][0]
        else:
            # Single output or regression
            shap_values_target = shap_values[0]
        
        # Aggregate across channels to get spatial importance
        if shap_values_target.ndim == 3:  # (C, H, W)
            spatial_importance = np.abs(shap_values_target).mean(axis=0)
        else:
            spatial_importance = np.abs(shap_values_target)
        
        # Normalize
        spatial_importance = (spatial_importance - spatial_importance.min()) / (spatial_importance.max() - spatial_importance.min() + 1e-8)
        
        # Upsample to original image size
        spatial_importance_full = cv2.resize(spatial_importance, (image.shape[1], image.shape[0]))
        
        return {
            'shap_values': shap_values_target,
            'spatial_importance': spatial_importance,
            'spatial_importance_full': spatial_importance_full,
            'predicted_class': pred_class,
            'predicted_class_name': self.class_names[pred_class],
            'target_class': target_class,
            'target_class_name': self.class_names[target_class],
            'probabilities': {self.class_names[i]: float(probabilities[0, i]) for i in range(self.num_classes)},
        }
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for model input.
        
        Args:
            image: Input image (H, W, 3) in range [0, 255]
        
        Returns:
            Preprocessed image (C, H, W) as numpy array
        """
        # Ensure uint8
        if image.dtype != np.uint8:
            image = (np.clip(image, 0, 1) * 255).astype(np.uint8)
        
        # Resize
        image_resized = cv2.resize(image, (224, 224))
        
        # Convert to float
        image_float = image_resized.astype(np.float32) / 255.0
        
        # Normalize (ImageNet statistics)
        image_normalized = (image_float - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        
        # Convert to CHW
        image_chw = np.transpose(image_normalized, (2, 0, 1))
        
        return image_chw
    
    def _create_background_samples(self, num_samples: int) -> np.ndarray:
        """
        Create background samples for SHAP baseline.
        
        Args:
            num_samples: Number of background samples
        
        Returns:
            Background samples (N, C, H, W)
        """
        # Create random background (blur or noise)
        background = np.random.randn(num_samples, 3, 224, 224).astype(np.float32)
        
        # Normalize
        background = (background - np.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)) / np.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
        
        return background
    
    def visualize_explanation(
        self,
        image: np.ndarray,
        explanation: Dict,
        figsize: Tuple[int, int] = (15, 5),
    ):
        """
        Visualize SHAP explanation.
        
        Args:
            image: Original image
            explanation: SHAP explanation results
            figsize: Figure size
        
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        # Original image
        axes[0].imshow(image.astype(np.uint8) if image.max() > 1 else image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # SHAP values heatmap
        spatial_importance = explanation['spatial_importance_full']
        im1 = axes[1].imshow(spatial_importance, cmap='jet')
        axes[1].set_title('SHAP Spatial Importance')
        axes[1].axis('off')
        plt.colorbar(im1, ax=axes[1])
        
        # Overlay
        image_normalized = image.astype(np.float32) / 255.0 if image.max() > 1 else image
        overlay = cv2.addWeighted(
            image_normalized,
            0.6,
            np.dstack([spatial_importance] * 3),
            0.4,
            0,
        )
        axes[2].imshow(overlay)
        axes[2].set_title('SHAP Overlay')
        axes[2].axis('off')
        
        plt.suptitle(f"Predicted: {explanation['predicted_class_name']} "
                     f"({explanation['probabilities'][explanation['predicted_class_name']]:.3f})",
                     fontsize=14)
        plt.tight_layout()
        
        return fig
    
    def compare_class_explanations(
        self,
        image: np.ndarray,
        num_classes: Optional[int] = None,
    ) -> Dict:
        """
        Generate SHAP explanations for all classes.
        
        Args:
            image: Input image
            num_classes: Number of classes to explain
        
        Returns:
            Dictionary with explanations for each class
        """
        if num_classes is None:
            num_classes = self.num_classes
        
        results = {}
        
        for class_idx in range(num_classes):
            explanation = self.explain_prediction(image, target_class=class_idx)
            results[self.class_names[class_idx]] = explanation
        
        return results
