"""
Main training script for student engagement classification.
Handles model training, validation, and checkpointing.
"""

import os
import sys
import yaml
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from datetime import datetime
import logging
import argparse

# Import custom modules
from utils.dataset import DAiSEEDataModule
from utils.trainer import Trainer, EarlyStoppingCallback
from utils.metrics import MetricsCalculator
from models.cnn import create_custom_cnn
from models.resnet import create_resnet, create_efficientnet
from models.vit import create_vit

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_device(use_cuda: bool = True) -> torch.device:
    """Setup device (GPU or CPU)."""
    if use_cuda and torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU")
    
    return device


def create_model(config: dict, device: torch.device) -> nn.Module:
    """Create model based on config."""
    architecture = config['model']['architecture'].lower()
    num_classes = config['data']['num_classes']
    dropout_rate = config['model']['dropout_rate']
    
    logger.info(f"Creating model: {architecture}")
    
    if architecture == "cnn":
        model = create_custom_cnn(
            num_classes=num_classes,
            dropout_rate=dropout_rate,
        )
    elif architecture == "resnet50":
        model = create_resnet(
            num_classes=num_classes,
            pretrained=config['model']['pretrained'],
            freeze_backbone=config['model']['freeze_backbone'],
            dropout_rate=dropout_rate,
        )
    elif architecture == "efficientnet_b0":
        model = create_efficientnet(
            num_classes=num_classes,
            pretrained=config['model']['pretrained'],
            freeze_backbone=config['model']['freeze_backbone'],
            dropout_rate=dropout_rate,
        )
    elif architecture == "vit":
        model = create_vit(
            num_classes=num_classes,
            pretrained=config['model']['pretrained'],
            freeze_backbone=config['model']['freeze_backbone'],
            dropout_rate=dropout_rate,
        )
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
    
    # Move model to device
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    
    return model


def create_loss_function(config: dict, class_weights: torch.Tensor = None) -> nn.Module:
    """Create loss function."""
    loss_type = config['training'].get('loss_function', 'crossentropy')
    
    if loss_type == "crossentropy":
        criterion = nn.CrossEntropyLoss()
    elif loss_type == "weighted_crossentropy":
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    elif loss_type == "focal":
        # Focal loss implementation
        criterion = FocalLoss(alpha=class_weights, gamma=2.0)
    else:
        raise ValueError(f"Unknown loss function: {loss_type}")
    
    logger.info(f"Using loss function: {loss_type}")
    return criterion


def train_model(config: dict, args: argparse.Namespace):
    """Main training function."""
    
    # Setup
    device = setup_device(config['seed'])
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config['seed'])
        torch.cuda.manual_seed_all(config['seed'])
    
    # Create output directories
    output_dirs = config['output']
    for key, path in output_dirs.items():
        Path(path).mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Training session: {datetime.now()}")
    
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
        augmentation_config=config['data']['augmentation'],
        seed=config['seed'],
    )
    
    dataloaders = data_module.get_dataloaders(use_augmentation=True)
    train_loader = dataloaders['train']
    val_loader = dataloaders['val']
    
    logger.info(f"Train samples: {len(data_module.train_paths)}")
    logger.info(f"Val samples: {len(data_module.val_paths)}")
    
    # Create model
    model = create_model(config, device)
    
    # Create loss function
    criterion = create_loss_function(config, data_module.class_weights.to(device))
    
    # Create optimizer
    optimizer_type = config['training']['optimizer'].lower()
    lr = float(config['training']['learning_rate'])
    wd = float(config['training']['weight_decay'])
    
    if optimizer_type == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    elif optimizer_type == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd, momentum=0.9)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_type}")
    
    # Create scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,
        T_mult=2,
    )
    
    # Mixed precision scaler
    scaler = None
    if config['training']['mixed_precision'] and torch.cuda.is_available():
        scaler = torch.cuda.amp.GradScaler()
    
    # Early stopping
    early_stopping = EarlyStoppingCallback(
        patience=config['training']['early_stopping']['patience'],
        min_delta=config['training']['early_stopping']['min_delta'],
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        device=device,
        loss_fn=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        gradient_clip=config['training']['gradient_clip'],
        early_stopping=early_stopping,
        checkpoint_dir=config['output']['checkpoint_dir'],
        mixed_precision=config['training']['mixed_precision'],
    )
    
    # Train
    logger.info("Starting training...")
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=config['training']['epochs'],
        verbose=True,
    )
    
    # Save final model
    final_model_path = os.path.join(config['output']['model_dir'], 'final_model.pt')
    trainer.save_model(final_model_path)
    logger.info(f"Final model saved to {final_model_path}")
    
    # Save history
    import json
    history_path = os.path.join(config['output']['log_dir'], 'training_history.json')
    with open(history_path, 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        history_json = {k: [float(v) for v in vals] for k, vals in history.items()}
        json.dump(history_json, f, indent=2)
    logger.info(f"Training history saved to {history_path}")
    
    return model, trainer, data_module


class FocalLoss(nn.Module):
    """Focal loss for handling class imbalance."""
    
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        p = torch.exp(-ce_loss)
        focal_loss = (1 - p) ** self.gamma * ce_loss
        return focal_loss.mean()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Train student engagement classification model")
    parser.add_argument('--config', type=str, default='config.yaml', help='Config file path')
    parser.add_argument('--resume', type=str, help='Resume from checkpoint')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Train
    model, trainer, data_module = train_model(config, args)
    
    logger.info("Training completed successfully!")


if __name__ == "__main__":
    main()
