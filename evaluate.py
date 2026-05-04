"""
Evaluation script for testing model performance on test set.
Generates metrics, confusion matrices, ROC curves, etc.
"""

import os
import torch
import numpy as np
import yaml
import argparse
import logging
from pathlib import Path

from utils.dataset import DAiSEEDataModule
from utils.metrics import MetricsCalculator
from models.cnn import create_custom_cnn
from models.resnet import create_resnet, create_efficientnet
from models.vit import create_vit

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
    
    # Load weights
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    
    logger.info(f"Loaded model from {model_path}")
    return model


@torch.no_grad()
def evaluate_model(
    model,
    test_loader,
    device,
    num_classes: int = 4,
    class_names: list = None,
):
    """Evaluate model on test set."""
    
    all_predictions = []
    all_targets = []
    all_probabilities = []
    
    model.eval()
    
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        logits = model(images)
        probabilities = torch.softmax(logits, dim=1)
        predictions = logits.argmax(dim=1)
        
        all_predictions.extend(predictions.cpu().numpy())
        all_targets.extend(labels.cpu().numpy())
        all_probabilities.extend(probabilities.cpu().numpy())
    
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    all_probabilities = np.array(all_probabilities)
    
    # Calculate metrics
    metrics_calc = MetricsCalculator(num_classes, class_names)
    metrics = metrics_calc.calculate_metrics(
        all_predictions,
        all_targets,
        all_probabilities,
    )
    
    return metrics, all_predictions, all_targets, all_probabilities, metrics_calc


def save_evaluation_results(metrics, output_dir: str, metrics_calc):
    """Save evaluation results."""
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Save metrics
    metrics_path = os.path.join(output_dir, 'metrics.txt')
    with open(metrics_path, 'w') as f:
        metrics_calc.print_metrics(metrics)
    
    # Save confusion matrix plot
    cm = metrics['confusion_matrix']
    fig = metrics_calc.plot_confusion_matrix(cm)
    cm_path = os.path.join(output_dir, 'confusion_matrix.png')
    fig.savefig(cm_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved confusion matrix to {cm_path}")
    
    # Save ROC curves
    if 'roc_auc_macro' in metrics:
        fig = metrics_calc.plot_roc_curves(
            metrics['all_targets'] if hasattr(metrics, 'all_targets') else np.array([]),
            metrics['all_probabilities'] if hasattr(metrics, 'all_probabilities') else np.array([]),
        )
        roc_path = os.path.join(output_dir, 'roc_curves.png')
        fig.savefig(roc_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved ROC curves to {roc_path}")
    
    logger.info(f"Evaluation results saved to {output_dir}")


def main():
    """Main evaluation function."""
    
    parser = argparse.ArgumentParser(description="Evaluate student engagement model")
    parser.add_argument('--config', type=str, default='config.yaml')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--output', type=str, default='./results/evaluation')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    device = setup_device()
    
    # Load data
    logger.info("Loading dataset...")
    data_module = DAiSEEDataModule(
        csv_path=config['data']['csv_annotations'],
        image_dir=config['data']['dataset_path'],
        batch_size=config['training']['batch_size'],
        image_size=config['data']['image_size'],
        num_workers=config['dataloader']['num_workers'],
        train_split=config['data']['train_split'],
        val_split=config['data']['val_split'],
        test_split=config['data']['test_split'],
        seed=config['seed'],
    )
    
    dataloaders = data_module.get_dataloaders(use_augmentation=False)
    test_loader = dataloaders['test']
    
    # Load model
    model = load_model(config, args.model, device)
    
    # Evaluate
    logger.info("Evaluating model...")
    metrics, predictions, targets, probabilities, metrics_calc = evaluate_model(
        model,
        test_loader,
        device,
        num_classes=config['data']['num_classes'],
        class_names=config['data']['class_names'],
    )
    
    # Print metrics
    metrics_calc.print_metrics(metrics)
    
    # Save results
    save_evaluation_results(metrics, args.output, metrics_calc)
    
    logger.info("Evaluation completed!")


if __name__ == "__main__":
    main()
