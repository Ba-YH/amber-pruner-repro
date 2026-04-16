"""
Robust-Norm Scoring mechanism for Amber Pruner.

Implements the weight-aware scoring functions described in Section 3 of the paper:
1. Naive top-k (magnitude-only)
2. Wanda-like scoring with min-normalized L2 norms
3. Robust-Norm Scoring with outlier removal + normalization
"""

import torch
from typing import Optional

# torch.quantile() crashes on tensors > ~2^24 elements.
# Subsample to 1M elements for stable percentile estimation.
_QUANTILE_SAMPLE_SIZE = 1_000_000


def _safe_quantile(tensor: torch.Tensor, q: float) -> torch.Tensor:
    """Compute quantile with subsampling for large tensors."""
    flat = tensor.flatten()
    if flat.numel() > _QUANTILE_SAMPLE_SIZE:
        indices = torch.randperm(flat.numel(), device=flat.device)[:_QUANTILE_SAMPLE_SIZE]
        flat = flat[indices]
    return torch.quantile(flat, q)


def naive_topk_score(activation: torch.Tensor) -> torch.Tensor:
    """Score activations purely by magnitude (baseline)."""
    return activation.abs()


def wanda_like_score(
    activation: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """
    Wanda-like scoring: S_ij = |X_ij| * (||W_{:,j}||_2 / min_k ||W_{:,k}||_2)

    Args:
        activation: (batch, seq_len, din) or (seq_len, din)
        weight: (dout, din)
    Returns:
        scores with same shape as activation
    """
    # channel-wise L2 norm of weight columns
    col_norms = weight.norm(p=2, dim=0)  # (din,)
    min_norm = col_norms.min().clamp(min=1e-8)
    normalized_norms = col_norms / min_norm  # (din,)
    return activation.abs() * normalized_norms.unsqueeze(0)


def robust_norm_score(
    activation: torch.Tensor,
    weight: torch.Tensor,
    low_percentile: float = 0.005,
    high_percentile: float = 0.995,
) -> torch.Tensor:
    """
    Robust-Norm Scoring (Equations 3-5 in the paper).

    Steps:
      1. Outlier removal: discard weights outside [Q_0.005, Q_0.995]
      2. Normalization: standardize remaining weights (zero-mean, unit-variance)
      3. Channel-wise L2 norm + Wanda-like scoring

    Args:
        activation: (batch, seq_len, din) or (seq_len, din)
        weight: (dout, din)
        low_percentile: lower percentile for outlier clipping
        high_percentile: upper percentile for outlier clipping
    Returns:
        scores with same shape as activation
    """
    w = weight.float()

    # Step 1: Outlier removal via percentile clipping
    q_low = _safe_quantile(w, low_percentile)
    q_high = _safe_quantile(w, high_percentile)
    w_clipped = w.clamp(min=q_low.item(), max=q_high.item())

    # Step 2: Normalization (zero-mean, unit-variance)
    mean = w_clipped.mean()
    std = w_clipped.std().clamp(min=1e-8)
    w_normalized = (w_clipped - mean) / std

    # Step 3: Channel-wise L2 norm
    col_norms = w_normalized.norm(p=2, dim=0)  # (din,)
    min_norm = col_norms.min().clamp(min=1e-8)
    normalized_norms = col_norms / min_norm

    return activation.abs() * normalized_norms.unsqueeze(0).to(activation.dtype)


def precompute_robust_norm_coefficients(
    weight: torch.Tensor,
    low_percentile: float = 0.005,
    high_percentile: float = 0.995,
) -> torch.Tensor:
    """
    Precompute the per-channel scaling factors offline (before deployment).
    These can be stored as auxiliary weights.

    Args:
        weight: (dout, din)
    Returns:
        coefficients: (din,) scaling factors
    """
    w = weight.float()
    q_low = _safe_quantile(w, low_percentile)
    q_high = _safe_quantile(w, high_percentile)
    w_clipped = w.clamp(min=q_low.item(), max=q_high.item())

    mean = w_clipped.mean()
    std = w_clipped.std().clamp(min=1e-8)
    w_normalized = (w_clipped - mean) / std

    col_norms = w_normalized.norm(p=2, dim=0)
    min_norm = col_norms.min().clamp(min=1e-8)
    return col_norms / min_norm
