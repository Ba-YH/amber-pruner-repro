"""
Outstanding-sparse: Amber Pruner + SmoothQuant W8A8/W4A8 (Table 2 family).

Two configurable axes on the feat/w4a8-and-24-fastpath branch:
  - weight_bits: 8 (per-channel W8, default) or 4 (per-group W4, group_size=128)
  - use_24_fastpath: try PyTorch SparseSemiStructuredTensor for 2:4 matmul
    (only meaningful when n=2, m=4)

Pipeline (prepare()):
  1. SmoothQuantFakeQuant with inverted=True, alpha (default 0.10), and the
     requested weight_bits/activation_bits — does smoothing, per-channel/per-group
     W fake-quant, and registers per-token A fake-quant hooks.
  2. For 2:4 + use_24_fastpath: swap target Linears with Fast24Linear
     wrappers that carry the sparsification scoring AND the sparse-matmul
     dispatch. The A8 hook installed by SmoothQuant still fires for the
     dense fallback path; Fast24Linear applies A8 quant manually on the
     fast path (to avoid bypassing the hook silently).
     For other N:M configs or when fastpath is off: use the original
     AmberPruner hook-based path.
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .pruner import AmberPruner
from .smoothquant import SmoothQuantFakeQuant
from .fast_linear import Fast24Linear
from .scoring import precompute_robust_norm_coefficients


_DEFAULT_QUANT_SKIP = {
    "llama-8b": {"skip_first_n_layers": 5, "skip_modules": ["down_proj"]},
    "qwen2-7b": {"skip_first_n_layers": 0, "skip_modules": ["down_proj"]},
    "qwen3-30b": {"skip_first_n_layers": 0, "skip_modules": ["gate_proj"]},
}


class OutstandingSparse:
    """Full Outstanding-sparse pipeline with configurable weight bits and 2:4 fastpath."""

    def __init__(
        self,
        model: nn.Module,
        n: int = 8,
        m: int = 16,
        scoring: str = "robust_norm",
        alpha: float = 0.10,
        weight_bits: int = 8,
        activation_bits: int = 8,
        weight_group_size: Optional[int] = None,
        use_24_fastpath: bool = False,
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
        self.scoring = scoring
        self.alpha = alpha
        self.weight_bits = weight_bits
        self.activation_bits = activation_bits
        self.weight_group_size = weight_group_size
        self.model_name = model_name or ""
        self.device = device
        self.calibration_data = calibration_data
        self.num_calibration_samples = num_calibration_samples

        # Fastpath only makes sense for 2:4
        self.use_24_fastpath = bool(use_24_fastpath) and (n, m) == (2, 4)
        if use_24_fastpath and (n, m) != (2, 4):
            print(f"[OutstandingSparse] use_24_fastpath ignored (n:m = {n}:{m} != 2:4)")

        self.quant_skip_config = quant_skip_config or self._default_quant_skip_config()

        self.sq = SmoothQuantFakeQuant(
            model=model,
            alpha=alpha,
            inverted=True,
            weight_bits=weight_bits,
            activation_bits=activation_bits,
            weight_group_size=weight_group_size,
            skip_first_n_layers=self.quant_skip_config["skip_first_n_layers"],
            skip_modules=self.quant_skip_config["skip_modules"],
            calibration_data=calibration_data,
            num_calibration_samples=num_calibration_samples,
            device=device,
        )

        # Hook-based pruner — used when NOT on the fastpath
        if not self.use_24_fastpath:
            self.pruner = AmberPruner(
                model=model,
                n=n,
                m=m,
                scoring=scoring,
                model_name=model_name,
                skip_config=skip_config,
                device=device,
            )
            self._skip_config_for_fast = None
        else:
            self.pruner = None
            # Reuse AmberPruner's skip_config resolution so the fast path
            # sparsifies the same Linears as the hook-based one would.
            _tmp = AmberPruner(model, n=n, m=m, scoring=scoring,
                               model_name=model_name, skip_config=skip_config,
                               device=device)
            self._skip_config_for_fast = _tmp.skip_config
            # don't register hooks
            self._fast_wrappers: List[Fast24Linear] = []

    def _default_quant_skip_config(self) -> Dict:
        key = self.model_name.lower()
        if "llama" in key and "8b" in key:
            return _DEFAULT_QUANT_SKIP["llama-8b"]
        if "qwen2" in key and "7b" in key:
            return _DEFAULT_QUANT_SKIP["qwen2-7b"]
        if "qwen3" in key and "30b" in key:
            return _DEFAULT_QUANT_SKIP["qwen3-30b"]
        return {"skip_first_n_layers": 0, "skip_modules": ["down_proj"]}

    # --- Fastpath module-swap helpers -----------------------------------

    def _should_prune_fast(self, name: str) -> bool:
        """Mirror AmberPruner._should_prune for the fast-path Linear selection."""
        cfg = self._skip_config_for_fast
        proj_type = None
        for p in ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]:
            if p in name:
                proj_type = p
                break
        if proj_type is None:
            return False
        layer_idx = None
        for part in name.split("."):
            if part.isdigit():
                layer_idx = int(part)
                break
        if proj_type in cfg.get("always_skip_modules", []):
            return False
        if proj_type in cfg.get("always_prune_modules", []):
            return True
        selective = cfg.get("selective_skip_layers", {})
        if proj_type in selective and layer_idx is not None:
            if layer_idx in selective[proj_type]:
                return False
        return True

    def _swap_linears_with_fast24(self):
        """Replace each target Linear with a Fast24Linear wrapper."""
        for name, module in list(self.model.named_modules()):
            if not isinstance(module, nn.Linear):
                continue
            if not self._should_prune_fast(name):
                continue

            # Precompute robust_norm coeff if needed
            coeff = None
            if self.scoring == "robust_norm":
                coeff = precompute_robust_norm_coefficients(module.weight.data)

            wrapper = Fast24Linear(
                linear=module,
                coeff=coeff,
                use_fastpath=True,
                act_quant_bits=self.activation_bits,
            )

            # setattr on the parent module
            parent_name, _, child_name = name.rpartition(".")
            parent = self.model.get_submodule(parent_name) if parent_name else self.model
            setattr(parent, child_name, wrapper)
            self._fast_wrappers.append(wrapper)

    def fastpath_stats(self):
        if not self.use_24_fastpath:
            return None
        agg = {"fast_calls": 0, "fast_falls": 0, "num_wrappers": len(self._fast_wrappers)}
        for w in self._fast_wrappers:
            s = w.fastpath_stats()
            agg["fast_calls"] += s["fast_calls"]
            agg["fast_falls"] += s["fast_falls"]
        return agg

    # --- Public API -----------------------------------------------------

    def prepare(self):
        self.sq.prepare()
        if self.use_24_fastpath:
            self._swap_linears_with_fast24()
        else:
            self.pruner.prepare()

    def remove(self):
        if self.pruner is not None:
            self.pruner.remove()
        self.sq.remove()
