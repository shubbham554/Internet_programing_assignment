"""
Evaluation metrics for multi-class classification.
Includes accuracy, precision, recall, F1, ROC-AUC, confusion matrix, etc.
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    auc,
    confusion_matrix,
    classification_report,
    cohen_kappa_score,
    matthews_corrcoef,
    precision_recall_curve,
)
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple, Optional, List
import logging

logger = logging.getLogger(__name__)


class MetricsCalculator:
    """
    Calculate comprehensive evaluation metrics for multi-class classification.
    """
    
    def __init__(self, num_classes: int = 4, class_names: Optional[List[str]] = None):
        """
        Initialize metrics calculator.
        
        Args:
            num_classes: Number of classes
            class_names: Names of classes
        """
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class {i}" for i in range(num_classes)]
        
        assert len(self.class_names) == num_classes, "Mismatch between num_classes and class_names"
    
    def calculate_metrics(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        probabilities: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        Calculate all metrics at once.
        
        Args:
            predictions: Predicted class labels
            targets: Ground truth labels
            probabilities: Prediction probabilities (for ROC-AUC)
        
        Returns:
            Dictionary with all metrics
        """
        assert len(predictions) == len(targets), "Mismatch between predictions and targets"
        
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(targets, predictions)
        metrics['precision_macro'] = precision_score(targets, predictions, average='macro', zero_division=0)
        metrics['precision_micro'] = precision_score(targets, predictions, average='micro', zero_division=0)
        metrics['precision_weighted'] = precision_score(targets, predictions, average='weighted', zero_division=0)
        
        metrics['recall_macro'] = recall_score(targets, predictions, average='macro', zero_division=0)
        metrics['recall_micro'] = recall_score(targets, predictions, average='micro', zero_division=0)
        metrics['recall_weighted'] = recall_score(targets, predictions, average='weighted', zero_division=0)
        
        metrics['f1_macro'] = f1_score(targets, predictions, average='macro', zero_division=0)
        metrics['f1_micro'] = f1_score(targets, predictions, average='micro', zero_division=0)
        metrics['f1_weighted'] = f1_score(targets, predictions, average='weighted', zero_division=0)
        
        # Per-class metrics
        precision_per_class = precision_score(targets, predictions, average=None, labels=range(self.num_classes), zero_division=0)
        recall_per_class = recall_score(targets, predictions, average=None, labels=range(self.num_classes), zero_division=0)
        f1_per_class = f1_score(targets, predictions, average=None, labels=range(self.num_classes), zero_division=0)
        
        metrics['precision_per_class'] = {self.class_names[i]: precision_per_class[i] for i in range(self.num_classes)}
        metrics['recall_per_class'] = {self.class_names[i]: recall_per_class[i] for i in range(self.num_classes)}
        metrics['f1_per_class'] = {self.class_names[i]: f1_per_class[i] for i in range(self.num_classes)}
        
        # Advanced metrics
        try:
            metrics['cohen_kappa'] = cohen_kappa_score(targets, predictions)
            metrics['matthews_corrcoef'] = matthews_corrcoef(targets, predictions)
        except Exception as e:
            logger.warning(f"Could not compute advanced metrics: {e}")
            metrics['cohen_kappa'] = 0.0
            metrics['matthews_corrcoef'] = 0.0
        
        # ROC-AUC
        if probabilities is not None:
            try:
                # One-vs-rest ROC-AUC
                y_bin = label_binarize(targets, classes=range(self.num_classes))
                metrics['roc_auc_macro'] = roc_auc_score(y_bin, probabilities, average='macro', multi_class='ovr')
                metrics['roc_auc_weighted'] = roc_auc_score(y_bin, probabilities, average='weighted', multi_class='ovr')
                
                # Per-class ROC-AUC
                roc_auc_per_class = {}
                for i in range(self.num_classes):
                    try:
                        roc_auc = roc_auc_score(y_bin[:, i], probabilities[:, i])
                        roc_auc_per_class[self.class_names[i]] = roc_auc
                    except:
                        roc_auc_per_class[self.class_names[i]] = 0.0
                
                metrics['roc_auc_per_class'] = roc_auc_per_class
            except Exception as e:
                logger.warning(f"Could not compute ROC-AUC: {e}")
                metrics['roc_auc_macro'] = 0.0
                metrics['roc_auc_weighted'] = 0.0
                metrics['roc_auc_per_class'] = {name: 0.0 for name in self.class_names}
        
        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(targets, predictions, labels=range(self.num_classes))
        
        # Classification report
        metrics['classification_report'] = classification_report(
            targets, predictions, target_names=self.class_names, output_dict=True, zero_division=0
        )
        
        return metrics
    
    def plot_confusion_matrix(self, cm: np.ndarray, figsize: Tuple[int, int] = (8, 6)) -> plt.Figure:
        """
        Plot confusion matrix.
        
        Args:
            cm: Confusion matrix
            figsize: Figure size
        
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            cbar=True,
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            ax=ax,
        )
        
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
        ax.set_title('Confusion Matrix')
        
        plt.tight_layout()
        return fig
    
    def plot_roc_curves(
        self,
        targets: np.ndarray,
        probabilities: np.ndarray,
        figsize: Tuple[int, int] = (10, 8),
    ) -> plt.Figure:
        """
        Plot ROC curves for all classes (one-vs-rest).
        
        Args:
            targets: Ground truth labels
            probabilities: Prediction probabilities
            figsize: Figure size
        
        Returns:
            Matplotlib figure
        """
        # Binarize targets
        y_bin = label_binarize(targets, classes=range(self.num_classes))
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot ROC curve for each class
        for i in range(self.num_classes):
            try:
                fpr, tpr, _ = roc_curve(y_bin[:, i], probabilities[:, i])
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, label=f'{self.class_names[i]} (AUC = {roc_auc:.3f})')
            except Exception as e:
                logger.warning(f"Could not plot ROC for class {i}: {e}")
        
        # Plot diagonal
        ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curves (One-vs-Rest)')
        ax.legend(loc='lower right')
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_pr_curves(
        self,
        targets: np.ndarray,
        probabilities: np.ndarray,
        figsize: Tuple[int, int] = (10, 8),
    ) -> plt.Figure:
        """
        Plot Precision-Recall curves for all classes.
        
        Args:
            targets: Ground truth labels
            probabilities: Prediction probabilities
            figsize: Figure size
        
        Returns:
            Matplotlib figure
        """
        # Binarize targets
        y_bin = label_binarize(targets, classes=range(self.num_classes))
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot PR curve for each class
        for i in range(self.num_classes):
            try:
                precision, recall, _ = precision_recall_curve(y_bin[:, i], probabilities[:, i])
                pr_auc = auc(recall, precision)
                ax.plot(recall, precision, label=f'{self.class_names[i]} (AUC = {pr_auc:.3f})')
            except Exception as e:
                logger.warning(f"Could not plot PR for class {i}: {e}")
        
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curves')
        ax.legend(loc='best')
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def print_metrics(self, metrics: Dict):
        """Pretty print metrics."""
        print("\n" + "="*60)
        print("EVALUATION METRICS")
        print("="*60)
        
        print(f"\nAccuracy: {metrics['accuracy']:.4f}")
        print(f"Precision (Macro): {metrics['precision_macro']:.4f}")
        print(f"Recall (Macro): {metrics['recall_macro']:.4f}")
        print(f"F1-Score (Macro): {metrics['f1_macro']:.4f}")
        print(f"Cohen's Kappa: {metrics['cohen_kappa']:.4f}")
        print(f"Matthews Corrcoef: {metrics['matthews_corrcoef']:.4f}")
        
        if 'roc_auc_macro' in metrics:
            print(f"ROC-AUC (Macro): {metrics['roc_auc_macro']:.4f}")
        
        print("\nPer-Class Metrics:")
        print("-" * 60)
        for class_name in self.class_names:
            print(f"\n{class_name}:")
            print(f"  Precision: {metrics['precision_per_class'].get(class_name, 0):.4f}")
            print(f"  Recall: {metrics['recall_per_class'].get(class_name, 0):.4f}")
            print(f"  F1-Score: {metrics['f1_per_class'].get(class_name, 0):.4f}")
        
        print("\n" + "="*60)
