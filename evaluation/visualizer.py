"""
Results visualization
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, auc, confusion_matrix
import seaborn as sns


class ResultsVisualizer:
    """Visualize forecasting results"""

    @staticmethod
    def plot_confusion_matrix(y_true, y_pred, save_path=None):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.xlabel('Predicted')
        plt.ylabel('Ground Truth')
        plt.title('Confusion Matrix')

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    @staticmethod
    def plot_roc_curve(y_true, y_proba, save_path=None):
        """Plot ROC curve"""
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend(loc="lower right")

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    @staticmethod
    def plot_metrics_over_time(metrics_history, save_path=None):
        """Plot metrics over training epochs"""
        epochs = range(1, len(metrics_history['train_loss']) + 1)

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Loss
        axes[0, 0].plot(epochs, metrics_history['train_loss'], label='Train')
        axes[0, 0].plot(epochs, metrics_history['val_loss'], label='Val')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training & Validation Loss')
        axes[0, 0].legend()

        # Accuracy
        axes[0, 1].plot(epochs, metrics_history['train_acc'], label='Train')
        axes[0, 1].plot(epochs, metrics_history['val_acc'], label='Val')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Training & Validation Accuracy')
        axes[0, 1].legend()

        # TSS
        axes[1, 0].plot(epochs, metrics_history['val_tss'], label='Val TSS')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('TSS')
        axes[1, 0].set_title('Validation TSS')
        axes[1, 0].legend()

        # HSS
        axes[1, 1].plot(epochs, metrics_history['val_hss'], label='Val HSS')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('HSS')
        axes[1, 1].set_title('Validation HSS')
        axes[1, 1].legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
