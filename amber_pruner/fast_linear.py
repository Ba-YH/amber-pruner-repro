"""
Fast 2:4 activation-sparse Linear with optional H100 Sparse Tensor Core dispatch.

Replaces an nn.Linear in-place. On each forward (prefill only):

  1. Compute per-element importance scores (magnitude, or precomputed
     robust-norm scaled magnitude).
  2. Derive a 2:4 mask along the last dimension.
  3. If use_fastpath=True AND shape is compatible AND PyTorch's
     to_sparse_semi_structured accepts the tensor: take the sparse path
     via F.linear(SparseSemiStructuredTensor, weight).
     Otherwise fall back to dense F.linear(x * mask, weight).
  4. Optionally apply per-token A<bits> fake-quant on activations before
     the matmul (needed on the fastpath because we bypass the Linear's
     forward pre-hooks).

NOTE: On PyTorch 2.6 + H100 (sm_90), the semi-structured sparse path is
correct but *slower* than dense F.linear for typical LLaMA shapes — the
dispatcher is not yet well-tuned for Hopper. The switch is here so you
can benchmark both and decide per-model / per-shape.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _generate_24_mask(scores: torch.Tensor) -> torch.Tensor:
    """2:4 mask along the last dim — keep top-2 of every 4 consecutive elements."""
    *batch, d = scores.shape
    assert d % 4 == 0, f"last dim {d} must be divisible by 4 for 2:4"
    g = scores.view(*batch, d // 4, 4)
    _, idx = g.topk(2, dim=-1)
    mask = torch.zeros_like(g)
    mask.scatter_(-1, idx, 1.0)
    return mask.view(*batch, d)


def _fake_quant_act(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Per-token (last-dim) dynamic symmetric fake-quant. Duplicated from
    smoothquant.py to avoid a cross-module import cycle."""
    orig = x.dtype
    xf = x.float()
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
    return ((xf / scale).round().clamp(qmin, qmax) * scale).to(orig)


class Fast24Linear(nn.Module):
    """Wrap an nn.Linear to do 2:4 activation sparsification before matmul."""

    def __init__(
        self,
        linear: nn.Linear,
        coeff: Optional[torch.Tensor] = None,
        use_fastpath: bool = False,
        act_quant_bits: Optional[int] = None,
    ):
        super().__init__()
        self.linear = linear
        self.use_fastpath = use_fastpath
        self.act_quant_bits = act_quant_bits   # None = don't quantize here (hook will)
        # coeff is (din,) per-input-channel importance scaling (from robust_norm).
        # Stored on the same device + dtype as the Linear's weight.
        if coeff is not None:
            coeff = coeff.to(linear.weight.device).to(linear.weight.dtype)
        self.register_buffer("coeff", coeff, persistent=False)
        self._fast_calls = 0
        self._fast_falls = 0

    @property
    def in_features(self):
        return self.linear.in_features

    @property
    def out_features(self):
        return self.linear.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Skip decode step (seq_len == 1): only prefill gets sparsified.
        seq_dim = x.shape[-2] if x.dim() >= 2 else 1
        if seq_dim <= 1:
            return self.linear(x)

        # Score + mask
        scores = x.abs()
        if self.coeff is not None:
            scores = scores * self.coeff
        mask = _generate_24_mask(scores)
        x_sparse = x * mask

        if self.use_fastpath:
            y = self._fast_matmul(x_sparse)
            if y is not None:
                self._fast_calls += 1
                return y
            self._fast_falls += 1

        # Dense fallback — invokes self.linear so any SmoothQuant A8 hook
        # registered on the Linear still fires.
        return self.linear(x_sparse)

    def _fast_matmul(self, x_sparse: torch.Tensor) -> Optional[torch.Tensor]:
        """Try F.linear via SparseSemiStructuredTensor. Returns None on fallback."""
        try:
            from torch.sparse import to_sparse_semi_structured
        except Exception:
            self._last_fail = "import SparseSemiStructured"
            return None

        orig_shape = x_sparse.shape
        if len(orig_shape) < 2:
            self._last_fail = f"dim<2: {orig_shape}"
            return None

        M = 1
        for s in orig_shape[:-1]:
            M *= s
        K = orig_shape[-1]

        # semi-structured requires both dims >= 16 and divisible by 16 (for bf16/fp16)
        if M < 16 or K < 16 or M % 16 != 0 or K % 16 != 0:
            self._last_fail = f"shape M={M} K={K}"
            return None

        x_flat = x_sparse.reshape(M, K).contiguous()

        # Apply A8 quant BEFORE sparse conversion, since the semi_structured
        # kernel bypasses forward pre-hooks on self.linear.
        if self.act_quant_bits is not None:
            x_flat = _fake_quant_act(x_flat, bits=self.act_quant_bits)

        try:
            xs = to_sparse_semi_structured(x_flat)
            # F.linear has a PyTorch 2.6 dispatch bug under inference_mode
            # (semi_sparse_view doesn't resolve -1), so we call matmul directly.
            y_flat = torch.matmul(xs, self.linear.weight.t())
            if self.linear.bias is not None:
                y_flat = y_flat + self.linear.bias
        except Exception as e:
            self._last_fail = f"{type(e).__name__}: {str(e)[:100]}"
            return None

        return y_flat.reshape(*orig_shape[:-1], -1)

    def fastpath_stats(self):
        return {"fast_calls": self._fast_calls, "fast_falls": self._fast_falls}
