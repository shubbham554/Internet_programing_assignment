"""
LIME (Local Interpretable Model-agnostic Explanations) for image classification.
Explains predictions by approximating model behavior locally with simple models.
Enhanced with CLAHE preprocessing and calibration for improved explanations.
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from lime import lime_image
from skimage.segmentation import mark_boundaries
from sklearn.preprocessing import normalize
from typing import Tuple, List, Optional, Dict
import logging
import torchvision.transforms as transforms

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


class EnhancedLIMEExplainer(LIMEExplainer):
    """
    Enhanced LIME explainer with CLAHE preprocessing and baseline calibration.
    
    Features:
    - CLAHE (Contrast Limited Adaptive Histogram Equalization) for illumination correction
    - Baseline subtraction for calibrated predictions
    - Temperature scaling for confidence adjustment
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device = torch.device("cpu"),
        num_classes: int = 4,
        class_names: Optional[List[str]] = None,
        use_clahe: bool = True,
        clahe_clip_limit: float = 1.2,
        clahe_tile_grid_size: Tuple[int, int] = (8, 8),
        baseline_tensor: Optional[torch.Tensor] = None,
        temperature: float = 0.8,
    ):
        """
        Initialize enhanced LIME explainer.
        
        Args:
            model: Target model
            device: Device for computation
            num_classes: Number of classes
            class_names: Names of classes
            use_clahe: Whether to use CLAHE preprocessing
            clahe_clip_limit: CLAHE clip limit
            clahe_tile_grid_size: CLAHE tile grid size
            baseline_tensor: Baseline tensor for calibration
            temperature: Temperature scaling factor
        """
        super().__init__(model, device, num_classes, class_names)
        
        self.use_clahe = use_clahe
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_grid_size = clahe_tile_grid_size
        self.baseline_tensor = baseline_tensor
        self.temperature = temperature
        
        if use_clahe:
            self.clahe = cv2.createCLAHE(
                clipLimit=clahe_clip_limit,
                tileGridSize=clahe_tile_grid_size
            )
        
        logger.info(f"Initialized Enhanced LIME explainer (CLAHE={use_clahe}, "
                   f"baseline={'Yes' if baseline_tensor is not None else 'No'})")
    
    def _apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE for illumination correction.
        
        Args:
            image: Input image (H, W, 3) in RGB format
        
        Returns:
            CLAHE-processed image
        """
        if not self.use_clahe:
            return image
        
        # Convert to LAB
        lab_img = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab_img)
        
        # Apply CLAHE to L channel
        cl = self.clahe.apply(l_channel)
        
        # Merge and convert back to RGB
        lab_processed = cv2.merge((cl, a_channel, b_channel))
        rgb_processed = cv2.cvtColor(lab_processed, cv2.COLOR_LAB2RGB)
        
        return rgb_processed
    
    def explain_prediction(
        self,
        image: np.ndarray,
        num_samples: int = 500,
        num_superpixels: int = 30,
        num_features: int = 5,
        apply_clahe: Optional[bool] = None,
        apply_baseline_calibration: bool = True,
    ) -> Tuple[np.ndarray, Dict, Dict]:
        """
        Generate enhanced LIME explanation with CLAHE and calibration.
        
        Args:
            image: Input image (H, W, 3) in RGB format, range [0, 255]
            num_samples: Number of LIME samples
            num_superpixels: Number of superpixels
            num_features: Number of features to highlight
            apply_clahe: Whether to apply CLAHE (overrides default)
            apply_baseline_calibration: Whether to apply baseline calibration
        
        Returns:
            Tuple of (explanation_image, boundaries_image, prediction_info)
        """
        use_clahe = apply_clahe if apply_clahe is not None else self.use_clahe
        
        # Preprocess image
        image_processed = image.copy().astype(np.uint8)
        if use_clahe:
            image_processed = self._apply_clahe(image_processed)
        
        # Get predictions
        image_resized = cv2.resize(image_processed, (224, 224))
        image_float = image_resized.astype(np.float32) / 255.0
        image_norm = (image_float - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        image_tensor = torch.from_numpy(image_norm).permute(2, 0, 1).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            logits = self.model(image_tensor)
            
            # Apply baseline calibration if available
            if apply_baseline_calibration and self.baseline_tensor is not None:
                logits = logits - self.baseline_tensor
            
            # Apply temperature scaling
            logits = logits / self.temperature
            
            probs = F.softmax(logits, dim=1)
            pred_class = logits.argmax(dim=1).item()
        
        # Create LIME explainer
        explainer = lime_image.LimeImageExplainer()
        
        # Define prediction function
        def batch_predict(images):
            batch = []
            for img in images:
                img_uint8 = (img * 255).astype(np.uint8) if img.max() <= 1 else img.astype(np.uint8)
                img_processed = self._apply_clahe(img_uint8) if use_clahe else img_uint8
                
                img_resized = cv2.resize(img_processed, (224, 224))
                img_float = img_resized.astype(np.float32) / 255.0
                img_norm = (img_float - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
                batch.append(torch.from_numpy(img_norm).permute(2, 0, 1))
            
            batch_tensor = torch.stack(batch).to(self.device)
            with torch.no_grad():
                outputs = self.model(batch_tensor)
                if apply_baseline_calibration and self.baseline_tensor is not None:
                    outputs = outputs - self.baseline_tensor
                outputs = outputs / self.temperature
                batch_probs = F.softmax(outputs, dim=1)
            
            return batch_probs.cpu().numpy()
        
        # Normalize image for LIME
        image_norm_float = image_float / 255.0 if image_processed.max() > 1 else image_float
        
        # Generate explanation
        explanation = explainer.explain_instance(
            image_norm_float,
            batch_predict,
            top_labels=min(3, self.num_classes),
            hide_color=0,
            num_samples=num_samples,
            num_superpixels=num_superpixels,
        )
        
        # Get explanation for predicted class
        temp, mask = explanation.get_image_and_mask(
            pred_class,
            positive_only=True,
            num_features=num_features,
            hide_rest=False,
        )
        
        # Create boundary visualization
        img_boundary = mark_boundaries(temp, mask)
        
        # Prepare prediction info
        prediction_info = {
            'predicted_class': pred_class,
            'predicted_class_name': self.class_names[pred_class],
            'confidence': float(probs[0, pred_class]),
            'probabilities': {self.class_names[i]: float(probs[0, i].item()) for i in range(self.num_classes)},
            'preprocessing': {
                'clahe_applied': use_clahe,
                'baseline_calibration': apply_baseline_calibration and self.baseline_tensor is not None,
                'temperature': self.temperature,
            },
        }
        
        return temp, img_boundary, prediction_info

