"""
Evaluation metrics for solar flare forecasting
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, auc, roc_curve
)


class FlareMetrics:
    """Compute solar flare forecasting metrics"""

    @staticmethod
    def compute_metrics(y_true, y_pred_proba, threshold=0.5):
        """
        Compute all metrics

        Args:
            y_true: Ground truth labels (0 or 1)
            y_pred_proba: Predicted probabilities for positive class
            threshold: Decision threshold
        """
        y_pred = (y_pred_proba > threshold).astype(int)

        metrics = {}

        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
        metrics['f1'] = f1_score(y_true, y_pred, zero_division=0)

        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        # True Skill Statistic (TSS)
        # TSS = TP/(TP+FN) - FP/(FP+TN)
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        metrics['tss'] = tpr - fpr

        # Heidke Skill Score (HSS)
        # HSS = 2(TP*TN - FP*FN) / [(TP+FN)(FN+TN) + (TP+FP)(FP+TN)]
        po = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
        pe = ((tp + fn) * (tp + fp) + (fp + tn) * (fn + tn)) / (tp + tn + fp + fn) ** 2
        metrics['hss'] = (po - pe) / (1 - pe) if (1 - pe) != 0 else 0

        # ROC-AUC
        try:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
        except:
            metrics['roc_auc'] = 0.5

        # Confusion matrix components
        metrics['tp'] = int(tp)
        metrics['tn'] = int(tn)
        metrics['fp'] = int(fp)
        metrics['fn'] = int(fn)

        return metrics

    @staticmethod
    def format_metrics(metrics):
        """Format metrics for display"""
        lines = []
        lines.append("=" * 50)
        lines.append("Solar Flare Forecasting Metrics")
        lines.append("=" * 50)
        lines.append(f"Accuracy:  {metrics['accuracy']:.4f}")
        lines.append(f"Precision: {metrics['precision']:.4f}")
        lines.append(f"Recall:    {metrics['recall']:.4f}")
        lines.append(f"F1 Score:  {metrics['f1']:.4f}")
        lines.append("-" * 50)
        lines.append(f"TSS (True Skill Statistic):     {metrics['tss']:.4f}")
        lines.append(f"HSS (Heidke Skill Score):       {metrics['hss']:.4f}")
        lines.append(f"ROC-AUC:                        {metrics['roc_auc']:.4f}")
        lines.append("-" * 50)
        lines.append(f"TP: {metrics['tp']}, TN: {metrics['tn']}")
        lines.append(f"FP: {metrics['fp']}, FN: {metrics['fn']}")
        lines.append("=" * 50)
        return "\n".join(lines)
