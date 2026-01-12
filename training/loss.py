"""
Loss functions for imbalanced solar flare data
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)


class FlareLoss(nn.Module):
    """
    Weighted cross-entropy loss for imbalanced solar flare data.
    
    Supports both standard weighted CE and focal loss.
    """

    def __init__(self, class_weights=None, alpha=0.75, gamma=3.0, use_focal=False):
        """
        Args:
            class_weights (list): Weight for each class [negative, positive]
                                 If None, will auto-compute from batch
            alpha (float): Focal loss alpha parameter (weight for positive class)
            gamma (float): Focal loss gamma parameter (focusing parameter)
            use_focal (bool): Whether to use focal loss
        """
        super().__init__()
        self.use_focal = use_focal
        self.alpha = alpha
        self.gamma = gamma

        if class_weights is not None:
            self.register_buffer('class_weights', torch.tensor(class_weights, dtype=torch.float32))
        else:
            self.class_weights = None

    def forward(self, logits, targets):
        """
        Args:
            logits: Model output (batch_size, 2)
            targets: Ground truth (batch_size,)
        
        Returns:
            Loss value
        """
        # Auto-compute class weights if not provided
        if self.class_weights is None:
            n_neg = (targets == 0).sum().float()
            n_pos = (targets == 1).sum().float()
            n_total = n_neg + n_pos
            
            if n_pos > 0 and n_neg > 0:
                # Inverse frequency weighting
                weight_neg = n_total / (2 * n_neg)
                weight_pos = n_total / (2 * n_pos)
                class_weights = torch.tensor([weight_neg, weight_pos], device=logits.device)
            else:
                class_weights = torch.ones(2, device=logits.device)
        else:
            class_weights = self.class_weights.to(logits.device)

        # Standard cross-entropy with class weights
        ce_loss = F.cross_entropy(logits, targets, weight=class_weights, reduction='none')

        if self.use_focal:
            # Focal loss: down-weight easy examples
            with torch.no_grad():
                p = F.softmax(logits, dim=1)
                pt = p[range(len(targets)), targets]  # Probability of true class
                focal_weight = (1 - pt) ** self.gamma
            
            # Apply focal weight
            focal_loss = focal_weight * ce_loss
            return focal_loss.mean()

        return ce_loss.mean()


class BalancedLoss(nn.Module):
    """
    Balanced binary cross-entropy loss.
    
    Uses BCEWithLogitsLoss with pos_weight to handle class imbalance.
    """

    def __init__(self, pos_weight=None):
        """
        Args:
            pos_weight (float): Weight for positive class. 
                               If None, auto-compute from batch.
                               Typical value: n_negative / n_positive
        """
        super().__init__()
        if pos_weight is not None:
            self.register_buffer('pos_weight', torch.tensor([pos_weight], dtype=torch.float32))
        else:
            self.pos_weight = None

    def forward(self, logits, targets):
        """
        Args:
            logits: Model output (batch_size, 2)
            targets: Ground truth (batch_size,)
        
        Returns:
            Loss value
        """
        # Extract positive class logits
        pos_logits = logits[:, 1]
        
        # Auto-compute pos_weight if not provided
        if self.pos_weight is None:
            n_neg = (targets == 0).sum().float()
            n_pos = (targets == 1).sum().float()
            
            if n_pos > 0:
                pos_weight = n_neg / n_pos
            else:
                pos_weight = torch.tensor(1.0, device=logits.device)
        else:
            pos_weight = self.pos_weight.to(logits.device)
        
        # Binary cross entropy with logits
        loss = F.binary_cross_entropy_with_logits(
            pos_logits,
            targets.float(),
            pos_weight=pos_weight
        )
        
        return loss


class FocalLoss(nn.Module):
    """
    Focal Loss for handling extreme class imbalance.
    
    From "Focal Loss for Dense Object Detection" (Lin et al., ICCV 2017)
    Focuses learning on hard examples.
    """

    def __init__(self, alpha=0.75, gamma=2.0, reduction='mean'):
        """
        Args:
            alpha (float): Weight for positive class [0, 1]
            gamma (float): Focusing parameter >= 0
                          gamma=0: equivalent to cross-entropy
                          gamma=2: recommended default
            reduction (str): 'mean' or 'sum'
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        """
        Args:
            logits: Model output (batch_size, 2)
            targets: Ground truth (batch_size,)
        
        Returns:
            Loss value
        """
        # Get probabilities
        probs = F.softmax(logits, dim=1)
        
        # Get probability of true class
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        pt = probs[range(len(targets)), targets]
        
        # Compute focal weight
        focal_weight = (1 - pt) ** self.gamma
        
        # Apply alpha weighting
        alpha_weight = torch.where(
            targets == 1,
            torch.tensor(self.alpha, device=logits.device),
            torch.tensor(1 - self.alpha, device=logits.device)
        )
        
        # Final focal loss
        loss = alpha_weight * focal_weight * ce_loss
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss