"""
Inference script with Explainable AI (XAI) visualization.
Demonstrates GradCAM, LIME, and SHAP explanations.
"""

import os
import torch
import numpy as np
import cv2
import yaml
import argparse
import logging
from pathlib import Path
import matplotlib.pyplot as plt

from models.cnn import create_custom_cnn
from models.resnet import create_resnet, create_efficientnet
from models.vit import create_vit
from xai.gradcam import GradCAM, ScoreCAM
from xai.lime_analysis import LIMEExplainer
from xai.shap_analysis import SHAPExplainer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_device(use_cuda: bool = True):
    """Setup device."""
    if use_cuda and torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
    return device


def load_model(config: dict, model_path: str, device: torch.device):
    """Load trained model."""
    architecture = config['model']['architecture'].lower()
    num_classes = config['data']['num_classes']
    
    if architecture == "cnn":
        model = create_custom_cnn(num_classes=num_classes)
    elif architecture == "resnet50":
        model = create_resnet(num_classes=num_classes, pretrained=False)
    elif architecture == "efficientnet_b0":
        model = create_efficientnet(num_classes=num_classes, pretrained=False)
    elif architecture == "vit":
        model = create_vit(num_classes=num_classes, pretrained=False)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
    
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    
    logger.info(f"Loaded model from {model_path}")
    return model


def preprocess_image(image_path: str, image_size: int = 224) -> torch.Tensor:
    """Preprocess image for model input."""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (image_size, image_size))
    
    # Normalize
    image_float = image.astype(np.float32) / 255.0
    image_normalized = (image_float - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    
    # Convert to tensor
    image_tensor = torch.from_numpy(image_normalized).permute(2, 0, 1).unsqueeze(0)
    
    return image_tensor, image


@torch.no_grad()
def predict_image(model, image_tensor: torch.Tensor, device, class_names: list):
    """Get prediction for image."""
    image_tensor = image_tensor.to(device)
    logits = model(image_tensor)
    probabilities = torch.softmax(logits, dim=1)
    
    pred_class = logits.argmax(dim=1).item()
    confidence = probabilities[0, pred_class].item()
    
    return pred_class, confidence, probabilities[0].cpu().numpy()


def explain_with_gradcam(
    model,
    image_tensor: torch.Tensor,
    original_image: np.ndarray,
    device,
    config: dict,
):
    """Generate GradCAM explanation."""
    
    logger.info("Generating GradCAM explanation...")
    
    # Get target layer
    if isinstance(model, type(model)):
        # For ResNet-based models
        if hasattr(model, 'features'):
            target_layer = model.features[-1]
        elif hasattr(model, 'backbone'):
            target_layer = model.backbone.layer4
        else:
            target_layer = list(model.modules())[-2]
    else:
        target_layer = list(model.modules())[-2]
    
    # Create GradCAM
    gradcam = GradCAM(model, target_layer, device)
    
    # Compute activation map
    activation_map = gradcam.compute_activation_map(
        image_tensor.to(device),
        smooth=config['xai']['gradcam']['smooth'],
        smooth_iterations=config['xai']['gradcam']['smooth_iterations'],
    )
    
    # Visualize
    heatmap, overlay = gradcam.visualize_activation_map(
        original_image,
        activation_map,
        alpha=config['visualization']['overlay_alpha'],
    )
    
    return {
        'activation_map': activation_map,
        'heatmap': heatmap,
        'overlay': overlay,
    }


def explain_with_lime(
    model,
    original_image: np.ndarray,
    device,
    config: dict,
    class_names: list,
):
    """Generate LIME explanation."""
    
    logger.info("Generating LIME explanation...")
    
    explainer = LIMEExplainer(
        model,
        device=device,
        num_classes=len(class_names),
        class_names=class_names,
    )
    
    explanation_image, mask, pred_info = explainer.explain_prediction(
        original_image,
        num_samples=config['xai']['lime']['num_samples'],
        num_superpixels=config['xai']['lime']['num_superpixels'],
        kernel_width=config['xai']['lime']['kernel_width'],
    )
    
    return {
        'explanation_image': explanation_image,
        'mask': mask,
        'pred_info': pred_info,
    }


def explain_with_shap(
    model,
    original_image: np.ndarray,
    device,
    config: dict,
    class_names: list,
):
    """Generate SHAP explanation."""
    
    logger.info("Generating SHAP explanation...")
    
    explainer = SHAPExplainer(
        model,
        device=device,
        num_classes=len(class_names),
        class_names=class_names,
        explainer_type=config['xai']['shap']['explainer_type'],
    )
    
    explanation = explainer.explain_prediction(
        original_image,
        num_samples=config['xai']['shap']['background_samples'],
    )
    
    return explanation


def visualize_all_explanations(
    original_image: np.ndarray,
    class_name: str,
    gradcam_result: dict,
    lime_result: dict,
    shap_result: dict,
    output_path: str,
):
    """Create comprehensive visualization of all explanations."""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Original image
    axes[0, 0].imshow(original_image.astype(np.uint8) if original_image.max() > 1 else original_image)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    # GradCAM heatmap
    axes[0, 1].imshow(gradcam_result['heatmap'])
    axes[0, 1].set_title('GradCAM Heatmap')
    axes[0, 1].axis('off')
    
    # GradCAM overlay
    axes[0, 2].imshow(gradcam_result['overlay'])
    axes[0, 2].set_title('GradCAM Overlay')
    axes[0, 2].axis('off')
    
    # LIME explanation
    axes[1, 0].imshow(lime_result['explanation_image'])
    axes[1, 0].set_title('LIME Explanation')
    axes[1, 0].axis('off')
    
    # SHAP spatial importance
    axes[1, 1].imshow(shap_result['spatial_importance_full'], cmap='jet')
    axes[1, 1].set_title('SHAP Spatial Importance')
    axes[1, 1].axis('off')
    
    # SHAP overlay
    image_normalized = original_image.astype(np.float32) / 255.0 if original_image.max() > 1 else original_image
    overlay_shap = cv2.addWeighted(
        image_normalized,
        0.6,
        np.dstack([shap_result['spatial_importance_full']] * 3),
        0.4,
        0,
    )
    axes[1, 2].imshow(overlay_shap)
    axes[1, 2].set_title('SHAP Overlay')
    axes[1, 2].axis('off')
    
    plt.suptitle(f"Prediction: {class_name}", fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved visualization to {output_path}")
    plt.close()


def main():
    """Main inference function."""
    
    parser = argparse.ArgumentParser(description="Explainable AI inference")
    parser.add_argument('--config', type=str, default='config.yaml')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--image', type=str, required=True, help='Path to image')
    parser.add_argument('--output', type=str, default='./results/inference')
    
    args = parser.parse_args()
    
    # Setup
    config = load_config(args.config)
    device = setup_device()
    
    # Create output directory
    Path(args.output).mkdir(parents=True, exist_ok=True)
    
    # Load model
    model = load_model(config, args.model, device)
    
    # Load and preprocess image
    logger.info(f"Loading image: {args.image}")
    image_tensor, original_image = preprocess_image(args.image, config['data']['image_size'])
    
    # Get prediction
    class_names = config['data']['class_names']
    pred_class, confidence, probabilities = predict_image(
        model, image_tensor, device, class_names
    )
    
    logger.info(f"Prediction: {class_names[pred_class]} ({confidence:.3f})")
    logger.info(f"All probabilities: {dict(zip(class_names, probabilities))}")
    
    # Generate explanations
    if config['xai']['gradcam']['enabled']:
        gradcam_result = explain_with_gradcam(
            model, image_tensor, original_image, device, config
        )
    
    if config['xai']['lime']['enabled']:
        lime_result = explain_with_lime(
            model, original_image, device, config, class_names
        )
    
    if config['xai']['shap']['enabled']:
        shap_result = explain_with_shap(
            model, original_image, device, config, class_names
        )
    
    # Save visualizations
    if config['xai']['gradcam']['enabled'] and config['xai']['lime']['enabled'] and config['xai']['shap']['enabled']:
        viz_path = os.path.join(args.output, f'xai_explanation_{class_names[pred_class]}.png')
        visualize_all_explanations(
            original_image,
            class_names[pred_class],
            gradcam_result,
            lime_result,
            shap_result,
            viz_path,
        )
    
    # Save individual results
    if config['xai']['gradcam']['enabled']:
        gcam_path = os.path.join(args.output, 'gradcam_overlay.png')
        cv2.imwrite(gcam_path, cv2.cvtColor(gradcam_result['overlay'], cv2.COLOR_RGB2BGR))
    
    logger.info("Inference completed!")


if __name__ == "__main__":
    main()
