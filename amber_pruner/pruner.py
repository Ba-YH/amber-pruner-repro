"""
AmberPruner: core pruning engine.

Applies N:M activation sparsity to linear projections during the prefill stage.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
from .scoring import naive_topk_score, wanda_like_score, robust_norm_score, precompute_robust_norm_coefficients
from .sparsity import generate_nm_mask, apply_nm_sparsity
from .sensitivity import get_skip_layers


class AmberPruner:
    """
    Training-free N:M activation sparsity for LLM prefill acceleration.

    Usage:
        pruner = AmberPruner(model, n=8, m=16, scoring="robust_norm")
        pruner.prepare()          # precompute coefficients + register hooks
        output = model(input_ids) # hooks automatically apply sparsity during prefill
        pruner.remove()           # remove hooks
    """

    SCORING_METHODS = {
        "naive_topk": "naive",
        "wanda_like": "wanda",
        "robust_norm": "robust",
    }

    def __init__(
        self,
        model: nn.Module,
        n: int = 8,
        m: int = 16,
        scoring: str = "robust_norm",
        model_name: Optional[str] = None,
        skip_config: Optional[Dict] = None,
        device: str = "cuda",
    ):
        self.model = model
        self.n = n
        self.m = m
        self.scoring = scoring
        self.model_name = model_name or ""
        self.device = device
        self.hooks = []
        self.coefficients = {}  # precomputed robust-norm coefficients

        # Determine skip configuration
        if skip_config is not None:
            self.skip_config = skip_config
        else:
            self.skip_config = get_skip_layers({}, self.model_name)

    def prepare(self):
        """Precompute scoring coefficients and register forward hooks."""
        self._precompute_coefficients()
        self._register_hooks()

    def remove(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def _should_prune(self, module_name: str) -> bool:
        """Determine if a module should be pruned based on skip config."""
        # Extract projection type and layer index
        proj_type = None
        layer_idx = None

        for proj in ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"]:
            if proj in module_name:
                proj_type = proj
                break

        if proj_type is None:
            return False

        # Extract layer index
        parts = module_name.split(".")
        for p in parts:
            if p.isdigit():
                layer_idx = int(p)
                break

        # Check always-skip modules
        always_skip = self.skip_config.get("always_skip_modules", [])
        if proj_type in always_skip:
            return False

        # Check always-prune modules
        always_prune = self.skip_config.get("always_prune_modules", [])
        if proj_type in always_prune:
            return True

        # Check selective skip layers
        selective = self.skip_config.get("selective_skip_layers", {})
        if proj_type in selective and layer_idx is not None:
            if layer_idx in selective[proj_type]:
                return False

        return True

    def _precompute_coefficients(self):
        """Precompute robust-norm scaling factors for all target modules."""
        if self.scoring != "robust_norm":
            return

        for name, module in self.model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not self._should_prune(name):
                continue

            coeff = precompute_robust_norm_coefficients(module.weight.data)
            self.coefficients[name] = coeff.to(self.device)

    def _compute_scores(
        self,
        activation: torch.Tensor,
        weight: torch.Tensor,
        module_name: str,
    ) -> torch.Tensor:
        """Compute importance scores based on the chosen scoring method."""
        if self.scoring == "naive_topk":
            return naive_topk_score(activation)
        elif self.scoring == "wanda_like":
            return wanda_like_score(activation, weight)
        elif self.scoring == "robust_norm":
            if module_name in self.coefficients:
                coeff = self.coefficients[module_name]
                return activation.abs() * coeff.unsqueeze(0).to(activation.dtype)
            else:
                return robust_norm_score(activation, weight)
        else:
            raise ValueError(f"Unknown scoring method: {self.scoring}")

    def _register_hooks(self):
        """Register forward pre-hooks on target linear layers."""
        for name, module in self.model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not self._should_prune(name):
                continue

            hook = module.register_forward_pre_hook(
                self._make_hook(name, module)
            )
            self.hooks.append(hook)

    def _make_hook(self, module_name: str, module: nn.Linear):
        """Create a forward pre-hook that applies N:M sparsity to the input."""
        def hook_fn(mod, inputs):
            x = inputs[0]
            # Only apply during prefill (seq_len > 1)
            seq_dim = x.shape[-2] if x.dim() >= 2 else 1
            if seq_dim <= 1:
                return inputs

            scores = self._compute_scores(x, mod.weight.data, module_name)
            mask = generate_nm_mask(scores, self.n, self.m)
            sparse_x = apply_nm_sparsity(x, mask)
            return (sparse_x,) + inputs[1:]

        return hook_fn

    def get_acceleration_ratio(self) -> float:
        """Estimate the fraction of linear computation being accelerated."""
        total_flops = 0
        pruned_flops = 0

        for name, module in self.model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            is_projection = False
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj"]:
                if proj in name:
                    is_projection = True
                    break
            if not is_projection:
                continue

            flops = module.in_features * module.out_features
            total_flops += flops
            if self._should_prune(name):
                pruned_flops += flops

        return pruned_flops / total_flops if total_flops > 0 else 0.0
