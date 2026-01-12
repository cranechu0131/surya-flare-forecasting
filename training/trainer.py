"""
Trainer class for solar flare forecasting
"""

import logging
from tqdm import tqdm
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


class FlareMetrics:
    """Compute metrics for solar flare forecasting"""

    def __init__(self) -> None:
        """Initialize metrics."""
        pass

    def compute(self, y_true, y_pred, y_probs: Optional[np.ndarray] = None):
        """
        Compute classification metrics.

        Args:
            y_true: Ground truth labels (numpy array)
            y_pred: Predicted labels (numpy array)
            y_probs: Prediction probabilities for positive class (optional)

        Returns:
            Dictionary containing metrics
        """
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(
                precision_score(y_true, y_pred, zero_division=0)
            ),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        }

        # Add AUC if probabilities are provided
        if y_probs is not None:
            try:
                metrics["auc"] = float(roc_auc_score(y_true, y_probs))
            except Exception:
                metrics["auc"] = 0.0

        return metrics

    def reset(self) -> None:
        """Reset metrics (placeholder for future stateful metrics)."""
        pass


class FlareForecastingTrainer:
    """Trainer for solar flare forecasting model"""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler,
        loss_fn: nn.Module,
        metrics=None,
        device: str = "cuda",
        config=None,
    ) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn
        self.device = device
        self.config = config

        # 不再使用外部传进来的 metrics，统一用内部的 FlareMetrics，避免导入错对象
        self.metrics = FlareMetrics()

        # Mixed precision training
        self.use_amp = config.training.get("use_amp", True) if config else False
        self.scaler = GradScaler() if self.use_amp else None

        # Gradient accumulation
        self.grad_accum_steps = (
            config.training.get("gradient_accumulation_steps", 1)
            if config
            else 1
        )

        # Best model tracking
        self.best_val_loss = float("inf")
        self.patience = 10
        self.patience_counter = 0

    def train_epoch(self, train_loader):
        """Train for one epoch with gradient accumulation"""
        self.model.train()
        total_loss = 0.0

        self.optimizer.zero_grad()

        pbar = tqdm(train_loader, desc="Training", leave=True)
        for batch_idx, batch in enumerate(pbar):
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)

            # Forward pass with mixed precision
            if self.use_amp:
                with autocast(dtype=torch.float16):
                    outputs = self.model(images)
                    loss = self.loss_fn(outputs, labels)
                    loss = loss / self.grad_accum_steps

                # Backward pass
                self.scaler.scale(loss).backward()
            else:
                outputs = self.model(images)
                loss = self.loss_fn(outputs, labels)
                loss = loss / self.grad_accum_steps
                loss.backward()

            # Optimizer step every N accumulation steps
            if (batch_idx + 1) % self.grad_accum_steps == 0:
                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                self.optimizer.zero_grad()

            total_loss += loss.item()
            avg_loss = total_loss / (batch_idx + 1)
            pbar.set_postfix({"loss": f"{avg_loss:.4f}"})

        return total_loss / len(train_loader), {}

    def validate_epoch(self, val_loader):
        """Validate for one epoch"""
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []

        with torch.no_grad():
            pbar = tqdm(val_loader, desc="Validating", leave=True)
            for batch in pbar:
                images = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)

                if self.use_amp:
                    with autocast(dtype=torch.float16):
                        outputs = self.model(images)
                        loss = self.loss_fn(outputs, labels)
                else:
                    outputs = self.model(images)
                    loss = self.loss_fn(outputs, labels)

                total_loss += loss.item()

                # Get predictions and probabilities
                probs = torch.softmax(outputs, dim=1)
                preds = torch.argmax(outputs, dim=1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                # Probability of positive class (assume binary classification)
                all_probs.extend(probs[:, 1].cpu().numpy())

                pbar.set_postfix(
                    {"loss": f"{total_loss / (pbar.n + 1):.4f}"}
                )

        avg_loss = total_loss / len(val_loader)
        metrics = self.metrics.compute(
            np.array(all_labels),
            np.array(all_preds),
            np.array(all_probs),
        )

        return avg_loss, metrics

    def train(self, train_loader, val_loader):
        """Training loop"""
        num_epochs = self.config.training.num_epochs if self.config else 30

        logger.info(f"Starting training for {num_epochs} epochs")
        logger.info(f"Using AMP: {self.use_amp}")
        logger.info(f"Gradient accumulation steps: {self.grad_accum_steps}")

        for epoch in range(num_epochs):
            logger.info(f"\nEpoch {epoch + 1}/{num_epochs}")

            # Train
            train_loss, _ = self.train_epoch(train_loader)

            # Validate
            val_loss, val_metrics = self.validate_epoch(val_loader)

            # Update scheduler
            if self.scheduler:
                self.scheduler.step()

            # Logging
            logger.info(f"Train Loss: {train_loss:.4f}")
            logger.info(f"Val Loss: {val_loss:.4f}")
            logger.info(f"Val Metrics: {val_metrics}")

            # Early stopping
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                self.save_checkpoint(f"best_model_epoch_{epoch}.pt")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break

    def evaluate(self, test_loader):
        """Evaluate on test set"""
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []

        with torch.no_grad():
            pbar = tqdm(test_loader, desc="Testing", leave=True)
            for batch in pbar:
                images = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)

                if self.use_amp:
                    with autocast(dtype=torch.float16):
                        outputs = self.model(images)
                        loss = self.loss_fn(outputs, labels)
                else:
                    outputs = self.model(images)
                    loss = self.loss_fn(outputs, labels)

                total_loss += loss.item()

                # Get predictions and probabilities
                probs = torch.softmax(outputs, dim=1)
                preds = torch.argmax(outputs, dim=1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())

        avg_loss = total_loss / len(test_loader)
        metrics = self.metrics.compute(
            np.array(all_labels),
            np.array(all_preds),
            np.array(all_probs),
        )

        return avg_loss, metrics

    def save_checkpoint(self, filename: str):
        """Save model checkpoint"""
        checkpoint = {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "best_loss": self.best_val_loss,
        }
        checkpoint_dir = (
            self.config.logging.checkpoint_dir
            if self.config
            else "./checkpoints"
        )
        torch.save(checkpoint, f"{checkpoint_dir}/{filename}")
        logger.info(f"Saved checkpoint: {filename}")

    def load_checkpoint(self, filename: str):
        """Load model checkpoint"""
        checkpoint_dir = (
            self.config.logging.checkpoint_dir
            if self.config
            else "./checkpoints"
        )
        checkpoint = torch.load(f"{checkpoint_dir}/{filename}")
        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.best_val_loss = checkpoint["best_loss"]
        logger.info(f"Loaded checkpoint: {filename}")
