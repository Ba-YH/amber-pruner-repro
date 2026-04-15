"""Unit tests for N:M sparsity mask generation."""

import torch
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from amber_pruner.sparsity import generate_nm_mask, apply_nm_sparsity
from amber_pruner.scoring import naive_topk_score, wanda_like_score, robust_norm_score


class TestNMSparsity:
    def test_2_4_mask_shape(self):
        scores = torch.randn(2, 16)
        mask = generate_nm_mask(scores, n=2, m=4)
        assert mask.shape == scores.shape

    def test_2_4_mask_count(self):
        """Each group of 4 should have exactly 2 non-zero elements."""
        scores = torch.randn(4, 32)
        mask = generate_nm_mask(scores, n=2, m=4)
        grouped = mask.reshape(4, -1, 4)
        counts = grouped.sum(dim=-1)
        assert (counts == 2).all()

    def test_8_16_mask_count(self):
        scores = torch.randn(4, 64)
        mask = generate_nm_mask(scores, n=8, m=16)
        grouped = mask.reshape(4, -1, 16)
        counts = grouped.sum(dim=-1)
        assert (counts == 8).all()

    def test_top_elements_kept(self):
        """The top-N elements by score should be kept."""
        scores = torch.tensor([[1.0, 4.0, 2.0, 3.0]])
        mask = generate_nm_mask(scores, n=2, m=4)
        assert mask[0, 1] == 1.0  # score=4 kept
        assert mask[0, 3] == 1.0  # score=3 kept
        assert mask[0, 0] == 0.0  # score=1 pruned
        assert mask[0, 2] == 0.0  # score=2 pruned

    def test_apply_sparsity(self):
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        mask = torch.tensor([[0.0, 1.0, 0.0, 1.0]])
        result = apply_nm_sparsity(x, mask)
        expected = torch.tensor([[0.0, 2.0, 0.0, 4.0]])
        assert torch.equal(result, expected)


class TestScoring:
    def test_naive_topk(self):
        x = torch.tensor([[-3.0, 1.0, 2.0, -4.0]])
        scores = naive_topk_score(x)
        assert scores[0, 3] > scores[0, 0]  # |-4| > |-3|

    def test_wanda_like(self):
        x = torch.randn(2, 8)
        w = torch.randn(16, 8)
        scores = wanda_like_score(x, w)
        assert scores.shape == x.shape

    def test_robust_norm(self):
        x = torch.randn(2, 8)
        w = torch.randn(16, 8)
        scores = robust_norm_score(x, w)
        assert scores.shape == x.shape
        assert not torch.isnan(scores).any()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
