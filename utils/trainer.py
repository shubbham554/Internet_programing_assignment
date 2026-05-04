"""
Training module with support for mixed precision, early stopping, checkpointing, etc.
"""

import os
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple, Any
import logging
from tqdm import tqdm
from datetime import datetime
import json

logger = logging.getLogger(__name__)


class EarlyStoppingCallback:
    """
    Early stopping callback to prevent overfitting.
    """
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0, restore_best: bool = True):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs without improvement before stopping
            min_delta: Minimum change in monitored value
            restore_best: Whether to restore best model weights
        """
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best = restore_best
        
        self.counter = 0
        self.best_value = None
        self.best_state_dict = None
        self.stopped = False
    
    def __call__(self, value: float, model_state_dict: Dict) -> bool:
        """
        Check if training should stop.
        
        Returns:
            True if training should stop
        """
        if self.best_value is None:
            self.best_value = value
            self.best_state_dict = {k: v.clone() for k, v in model_state_dict.items()}
        elif value < self.best_value + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.stopped = True
                return True
        else:
            self.best_value = value
            self.best_state_dict = {k: v.clone() for k, v in model_state_dict.items()}
            self.counter = 0
        
        return False


class Trainer:
    """
    Training class for deep learning models.
    Supports mixed precision, gradient clipping, learning rate scheduling, etc.
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        loss_fn: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
        scaler: Optional[torch.cuda.amp.GradScaler] = None,
        gradient_clip: float = 1.0,
        early_stopping: Optional[EarlyStoppingCallback] = None,
        checkpoint_dir: str = "./checkpoints",
        mixed_precision: bool = False,
    ):
        """
        Initialize trainer.
        
        Args:
            model: Model to train
            device: Device to use for training
            loss_fn: Loss function
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            scaler: Gradient scaler for mixed precision
            gradient_clip: Gradient clipping value
            early_stopping: Early stopping callback
            checkpoint_dir: Directory for saving checkpoints
            mixed_precision: Whether to use mixed precision training
        """
        self.model = model
        self.device = device
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scaler = scaler
        self.gradient_clip = gradient_clip
        self.early_stopping = early_stopping
        self.mixed_precision = mixed_precision
        
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'learning_rate': [],
        }
        
        logger.info(f"Initialized trainer on device: {device}")
    
    def train_epoch(self, train_loader) -> Tuple[float, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training dataloader
        
        Returns:
            Tuple of (average loss, accuracy)
        """
        self.model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        pbar = tqdm(train_loader, desc="Training", leave=False)
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            if self.mixed_precision and self.scaler:
                with torch.cuda.amp.autocast():
                    outputs = self.model(images)
                    loss = self.loss_fn(outputs, labels)
                
                # Backward pass with scaled loss
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.gradient_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # Standard training
                outputs = self.model(images)
                loss = self.loss_fn(outputs, labels)
                
                loss.backward()
                
                # Gradient clipping
                if self.gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                
                self.optimizer.step()
            
            # Calculate accuracy
            _, predicted = torch.max(outputs, 1)
            total_correct += (predicted == labels).sum().item()
            total_samples += labels.size(0)
            
            total_loss += loss.item() * labels.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / total_samples
        accuracy = total_correct / total_samples
        
        return avg_loss, accuracy
    
    @torch.no_grad()
    def validate(self, val_loader) -> Tuple[float, float]:
        """
        Validate model.
        
        Args:
            val_loader: Validation dataloader
        
        Returns:
            Tuple of (average loss, accuracy)
        """
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        pbar = tqdm(val_loader, desc="Validation", leave=False)
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            if self.mixed_precision:
                with torch.cuda.amp.autocast():
                    outputs = self.model(images)
                    loss = self.loss_fn(outputs, labels)
            else:
                outputs = self.model(images)
                loss = self.loss_fn(outputs, labels)
            
            _, predicted = torch.max(outputs, 1)
            total_correct += (predicted == labels).sum().item()
            total_samples += labels.size(0)
            
            total_loss += loss.item() * labels.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / total_samples
        accuracy = total_correct / total_samples
        
        return avg_loss, accuracy
    
    def train(
        self,
        train_loader,
        val_loader,
        epochs: int,
        verbose: bool = True,
    ) -> Dict[str, list]:
        """
        Train model for specified number of epochs.
        
        Args:
            train_loader: Training dataloader
            val_loader: Validation dataloader
            epochs: Number of epochs to train
            verbose: Whether to print progress
        
        Returns:
            Training history dictionary
        """
        logger.info(f"Starting training for {epochs} epochs")
        
        for epoch in range(epochs):
            # Train
            train_loss, train_acc = self.train_epoch(train_loader)
            
            # Validate
            val_loss, val_acc = self.validate(val_loader)
            
            # Learning rate scheduling
            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()
            
            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            
            if verbose:
                print(f"Epoch [{epoch+1}/{epochs}] "
                      f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
                      f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f} | "
                      f"LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Save checkpoint if best
            if epoch > 0 and val_loss < min(self.history['val_loss'][:-1]):
                self._save_checkpoint(epoch, val_loss)
            
            # Early stopping
            if self.early_stopping:
                should_stop = self.early_stopping(val_loss, self.model.state_dict())
                if should_stop:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    if self.early_stopping.restore_best and self.early_stopping.best_state_dict:
                        self.model.load_state_dict(self.early_stopping.best_state_dict)
                    break
        
        logger.info("Training completed")
        return self.history
    
    def _save_checkpoint(self, epoch: int, val_loss: float):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'history': self.history,
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}_loss_{val_loss:.4f}.pt"
        torch.save(checkpoint, path)
        logger.debug(f"Saved checkpoint: {path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'scheduler_state_dict' in checkpoint and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.history = checkpoint.get('history', self.history)
        logger.info(f"Loaded checkpoint from {checkpoint_path}")
    
    def save_model(self, model_path: str):
        """Save model weights."""
        torch.save(self.model.state_dict(), model_path)
        logger.info(f"Saved model to {model_path}")
    
    def load_model(self, model_path: str):
        """Load model weights."""
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        logger.info(f"Loaded model from {model_path}")
