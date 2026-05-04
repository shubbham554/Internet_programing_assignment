"""
LIME (Local Interpretable Model-agnostic Explanations) for image classification.
Explains predictions by approximating model behavior locally with simple models.
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from lime import lime_image
from sklearn.preprocessing import normalize
from typing import Tuple, List, Optional
import logging

logger = logging.getLogger(__name__)


class LIMEExplainer:
    """
    LIME explainer for image classification models.
    
    Explains model predictions by:
    1. Segmenting image into superpixels
    2. Creating perturbed versions by masking superpixels
    3. Getting model predictions for perturbed images
    4. Fitting local linear model to understand feature importance
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device = torch.device("cpu"),
        num_classes: int = 4,
        class_names: Optional[List[str]] = None,
    ):
        """
        Initialize LIME explainer.
        
        Args:
            model: Target model
            device: Device for computation
            num_classes: Number of classes
            class_names: Names of classes
        """
        self.model = model
        self.device = device
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class {i}" for i in range(num_classes)]
        
        logger.info(f"Initialized LIME explainer with {num_classes} classes")
    
    def explain_prediction(
        self,
        image: np.ndarray,
        num_samples: int = 1000,
        num_superpixels: int = 50,
        kernel_width: float = 0.25,
        hide_color: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, dict]:
        """
        Generate LIME explanation for image prediction.
        
        Args:
            image: Input image (H, W, 3) in range [0, 255] or [0, 1]
            num_samples: Number of perturbed samples to generate
            num_superpixels: Approximate number of superpixels
            kernel_width: Gaussian kernel width for similarity weighting
            hide_color: Color for masking superpixels (0-255)
        
        Returns:
            Tuple of (explanation_image, weights, prediction_info)
        """
        # Normalize image if needed
        if image.max() > 1:
            image_normalized = image.astype(np.float32) / 255.0
        else:
            image_normalized = image.astype(np.float32)
        
        # Create LIME explainer
        explainer = lime_image.LimeImageExplainer()
        
        # Predict function for LIME
        def predict_fn(images):
            """Wrapper for model predictions."""
            batch = []
            for img in images:
                # Denormalize if needed
                if img.max() <= 1:
                    img_uint8 = (img * 255).astype(np.uint8)
                else:
                    img_uint8 = img.astype(np.uint8)
                
                # Preprocess for model
                img_preprocessed = self._preprocess_image(img_uint8)
                batch.append(img_preprocessed)
            
            batch_tensor = torch.stack(batch).to(self.device)
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(batch_tensor)
                probabilities = F.softmax(outputs, dim=1)
            
            return probabilities.cpu().numpy()
        
        # Generate explanation
        explanation = explainer.explain_instance(
            image_normalized,
            predict_fn,
            top_labels=self.num_classes,
            hide_color=hide_color,
            num_samples=num_samples,
            num_superpixels=num_superpixels,
            kernel_width=kernel_width,
        )
        
        # Get explanation for top predicted class
        top_class = explanation.top_labels[0]
        
        # Get superpixel importance weights
        exp_weights = np.array(explanation.local_exp[top_class])
        
        # Create explanation image
        explanation_image, mask = explanation.get_image_and_mask(
            top_class,
            positive_only=True,
            num_features=min(10, num_superpixels),
            hide_rest=False,
        )
        
        # Prepare prediction info
        probs = predict_fn(np.array([image_normalized]))[0]
        prediction_info = {
            'predicted_class': top_class,
            'predicted_class_name': self.class_names[top_class],
            'confidence': float(probs[top_class]),
            'probabilities': {self.class_names[i]: float(probs[i]) for i in range(self.num_classes)},
            'feature_weights': {f"feature_{i}": float(w) for i, w in exp_weights},
        }
        
        return explanation_image, mask, prediction_info
    
    def _preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """Preprocess image for model input."""
        # Resize
        image_resized = cv2.resize(image, (224, 224))
        
        # Normalize (assuming ImageNet normalization)
        image_float = image_resized.astype(np.float32) / 255.0
        image_normalized = (image_float - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        
        # Convert to tensor
        image_tensor = torch.from_numpy(image_normalized).permute(2, 0, 1).unsqueeze(0)
        
        return image_tensor.squeeze(0)  # Return single image tensor
    
    def visualize_explanation(
        self,
        original_image: np.ndarray,
        explanation_image: np.ndarray,
        figsize: Tuple[int, int] = (12, 4),
    ):
        """
        Visualize LIME explanation.
        
        Args:
            original_image: Original image
            explanation_image: Explanation image
            figsize: Figure size
        
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Original image
        if original_image.max() <= 1:
            axes[0].imshow(original_image)
        else:
            axes[0].imshow(original_image.astype(np.uint8))
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Explanation
        axes[1].imshow(explanation_image)
        axes[1].set_title('LIME Explanation')
        axes[1].axis('off')
        
        plt.tight_layout()
        return fig
    
    def compare_multiple_predictions(
        self,
        images: List[np.ndarray],
        labels: Optional[List[str]] = None,
        num_samples: int = 500,
    ) -> dict:
        """
        Compare LIME explanations across multiple images.
        
        Args:
            images: List of images
            labels: Labels for images
            num_samples: Number of LIME samples
        
        Returns:
            Dictionary with comparison results
        """
        results = {
            'images': [],
            'explanations': [],
            'predictions': [],
        }
        
        for i, image in enumerate(images):
            exp_image, mask, pred_info = self.explain_prediction(
                image,
                num_samples=num_samples,
            )
            
            results['images'].append(image)
            results['explanations'].append(exp_image)
            results['predictions'].append(pred_info)
            
            label = labels[i] if labels else f"Image {i+1}"
            logger.info(f"{label}: Predicted {pred_info['predicted_class_name']} "
                       f"({pred_info['confidence']:.3f})")
        
        return results
