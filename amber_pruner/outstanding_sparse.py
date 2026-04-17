"""
Outstanding-sparse: Amber Pruner + SmoothQuant W8A8 (Table 2 in the paper).

The key difference from the standard SmoothQuant-W8A8 baseline is the
INVERTED scaling factor s_hat = 1/s, which *expands* the activation range
(rather than compressing it) to make N:M structured sparsity patterns
more prominent. A small alpha (e.g. 0.10) is preferred.

Pipeline:
    1. SmoothQuantW8A8 with inverted=True, alpha=0.10
    2. AmberPruner activation sparsification on top
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional

from .pruner import AmberPruner
from .smoothquant import SmoothQuantW8A8


_DEFAULT_QUANT_SKIP = {
    "llama-8b": {"skip_first_n_layers": 5, "skip_modules": ["down_proj"]},
    "qwen2-7b": {"skip_first_n_layers": 0, "skip_modules": ["down_proj"]},
    "qwen3-30b": {"skip_first_n_layers": 0, "skip_modules": ["gate_proj"]},
}


class OutstandingSparse:
    """Full Outstanding-sparse pipeline: inverted SmoothQuant-W8A8 + Amber Pruner."""

    def __init__(
        self,
        model: nn.Module,
        n: int = 8,
        m: int = 16,
        scoring: str = "robust_norm",
        alpha: float = 0.10,
        model_name: Optional[str] = None,
        skip_config: Optional[Dict] = None,
        quant_skip_config: Optional[Dict] = None,
        device: str = "cuda",
        calibration_data=None,
        num_calibration_samples: int = 50,
    ):
        self.model = model
        self.n = n
        self.m = m
        self.alpha = alpha
        self.model_name = model_name or ""
        self.device = device
        self.calibration_data = calibration_data
        self.num_calibration_samples = num_calibration_samples

        self.quant_skip_config = quant_skip_config or self._default_quant_skip_config()

        self.sq = SmoothQuantW8A8(
            model=model,
            alpha=alpha,
            inverted=True,  # Outstanding-sparse uses ŝ = 1/s
            skip_first_n_layers=self.quant_skip_config["skip_first_n_layers"],
            skip_modules=self.quant_skip_config["skip_modules"],
            calibration_data=calibration_data,
            num_calibration_samples=num_calibration_samples,
            device=device,
        )

        self.pruner = AmberPruner(
            model=model,
            n=n,
            m=m,
            scoring=scoring,
            model_name=model_name,
            skip_config=skip_config,
            device=device,
        )

    def _default_quant_skip_config(self) -> Dict:
        key = self.model_name.lower()
        if "llama" in key and "8b" in key:
            return _DEFAULT_QUANT_SKIP["llama-8b"]
        if "qwen2" in key and "7b" in key:
            return _DEFAULT_QUANT_SKIP["qwen2-7b"]
        if "qwen3" in key and "30b" in key:
            return _DEFAULT_QUANT_SKIP["qwen3-30b"]
        return {"skip_first_n_layers": 0, "skip_modules": ["down_proj"]}

    def prepare(self):
        """Apply SmoothQuant-W8A8 first, then register Amber Pruner hooks on top."""
        self.sq.prepare()
        self.pruner.prepare()

    def remove(self):
        self.pruner.remove()
        self.sq.remove()
