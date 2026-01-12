"""
Evaluation on test set
"""

import torch
import numpy as np
from tqdm import tqdm
import logging
from training.metrics import FlareMetrics

logger = logging.getLogger(__name__)


class FlareEvaluator:
    """Evaluate flare forecasting model"""

    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()

    @torch.no_grad()
    def evaluate(self, test_loader):
        """
        Evaluate model on test set

        Returns:
            metrics (dict): Evaluation metrics
            predictions (np.ndarray): Model predictions
            targets (np.ndarray): Ground truth labels
        """
        all_preds = []
        all_targets = []
        all_probs = []
        all_timestamps = []

        pbar = tqdm(test_loader, desc='Evaluating')

        for batch in pbar:
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            timestamps = batch['timestamp']

            logits = self.model(images)
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)

            all_probs.extend(probs[:, 1].cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())
            all_timestamps.extend(timestamps)

        # Compute metrics
        metrics = FlareMetrics.compute_metrics(all_targets, all_probs)

        # Print results
        logger.info("\n" + FlareMetrics.format_metrics(metrics))

        return metrics, np.array(all_preds), np.array(all_targets), np.array(all_probs), all_timestamps

    def get_predictions_df(self, test_loader):
        """Get predictions as DataFrame"""
        import pandas as pd

        metrics, preds, targets, probs, timestamps = self.evaluate(test_loader)

        df = pd.DataFrame({
            'timestamp': timestamps,
            'prediction': preds,
            'probability': probs,
            'ground_truth': targets,
            'correct': preds == targets
        })

        return df, metrics
