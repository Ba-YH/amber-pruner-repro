"""
N:M structured sparsity mask generation.

Given scores for each activation element, generate masks that retain
exactly N elements out of every M consecutive elements.
"""

import torch


def generate_nm_mask(
    scores: torch.Tensor,
    n: int,
    m: int,
) -> torch.Tensor:
    """
    Generate an N:M structured sparsity mask based on scores.

    For every group of M consecutive elements along the last dimension,
    keep the top-N elements (by score) and zero out the rest.

    Args:
        scores: (..., dim) tensor of importance scores
        n: number of elements to keep per group
        m: group size
    Returns:
        mask: binary tensor with same shape as scores (1 = keep, 0 = prune)
    """
    assert n < m, f"n ({n}) must be less than m ({m})"
    *batch_dims, dim = scores.shape
    assert dim % m == 0, f"Last dim ({dim}) must be divisible by m ({m})"

    num_groups = dim // m
    # Reshape to (..., num_groups, m)
    scores_grouped = scores.reshape(*batch_dims, num_groups, m)

    # Get top-n indices within each group
    _, topk_indices = scores_grouped.topk(n, dim=-1)

    # Build mask
    mask_grouped = torch.zeros_like(scores_grouped)
    mask_grouped.scatter_(-1, topk_indices, 1.0)

    return mask_grouped.reshape(*batch_dims, dim)


def apply_nm_sparsity(
    activation: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Apply the N:M mask to activation tensor."""
    return activation * mask
