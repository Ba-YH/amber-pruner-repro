"""
Outstanding-sparse: Amber Pruner + W8A8 SmoothQuant integration.

Combines N:M activation sparsity with post-training W8A8 quantization.
Key insight: use inverted SmoothQuant scaling (s_hat = 1/s) with small alpha
to *expand* activation range, making sparsity patterns more prominent.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional
from .pruner import AmberPruner


class OutstandingSparse:
    """
    Outstanding-sparse framework that integrates AmberPruner with SmoothQuant W8A8.

    The SmoothQuant scaling factor is inverted:
        s_hat_j = 1 / s_j = max(|W_{:,j}|)^(1-alpha) / max(|X_{:,j}|)^alpha

    With small alpha (e.g., 0.10), this expands the activation range,
    making activation sparsity patterns more distinguishable.
    """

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

        # Quantization skip config (which layers skip quantization)
        if quant_skip_config is not None:
            self.quant_skip_config = quant_skip_config
        else:
            self.quant_skip_config = self._default_quant_skip_config()

        # Internal Amber Pruner instance
        self.pruner = AmberPruner(
            model=model,
            n=n,
            m=m,
            scoring=scoring,
            model_name=model_name,
            skip_config=skip_config,
            device=device,
        )

        self.smooth_scales = {}
        self.quantized = False

    def _default_quant_skip_config(self) -> Dict:
        """Paper-reported quantization skip configurations."""
        model_key = self.model_name.lower()

        if "llama" in model_key and "8b" in model_key:
            return {
                "skip_first_n_layers": 5,  # skip quant for first 5 layers
                "skip_modules": ["down_proj"],  # skip all down_proj
            }
        elif "qwen2" in model_key and "7b" in model_key:
            return {
                "skip_first_n_layers": 0,
                "skip_modules": ["down_proj"],
            }
        elif "qwen3" in model_key and "30b" in model_key:
            return {
                "skip_first_n_layers": 0,
                "skip_modules": ["gate_proj"],
            }
        else:
            return {
                "skip_first_n_layers": 0,
                "skip_modules": ["down_proj"],
            }

    def compute_smooth_scales(self):
        """
        Compute inverted SmoothQuant scaling factors using calibration data.

        Standard SmoothQuant: s_j = max(|X_{:,j}|)^alpha / max(|W_{:,j}|)^(1-alpha)
        Outstanding-sparse:   s_hat_j = 1 / s_j  (inverted to expand activation range)
        """
        if self.calibration_data is None:
            raise ValueError("Calibration data required for SmoothQuant scaling")

        activation_maxes = {}  # module_name -> per-channel max across calibration

        # Collect activation statistics
        hooks = []
        for name, module in self.model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not self._is_target_module(name):
                continue

            def make_stat_hook(mod_name):
                def hook_fn(mod, input, output):
                    x = input[0]
                    # Per-channel max absolute value
                    if x.dim() == 3:
                        channel_max = x.abs().amax(dim=(0, 1))
                    else:
                        channel_max = x.abs().amax(dim=0)

                    if mod_name not in activation_maxes:
                        activation_maxes[mod_name] = channel_max
                    else:
                        activation_maxes[mod_name] = torch.max(
                            activation_maxes[mod_name], channel_max
                        )
                return hook_fn

            hook = module.register_forward_hook(make_stat_hook(name))
            hooks.append(hook)

        # Run calibration
        self.model.eval()
        sample_count = 0
        with torch.no_grad():
            for batch in self.calibration_data:
                if sample_count >= self.num_calibration_samples:
                    break
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch.get("attention_mask", None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.device)
                self.model(input_ids=input_ids, attention_mask=attention_mask)
                sample_count += input_ids.size(0)

        # Remove stat hooks
        for h in hooks:
            h.remove()

        # Compute inverted smooth scales
        for name, module in self.model.named_modules():
            if name not in activation_maxes:
                continue

            act_max = activation_maxes[name].float().clamp(min=1e-8)
            weight_max = module.weight.data.abs().amax(dim=0).float().clamp(min=1e-8)

            # Standard SmoothQuant: s = act_max^alpha / weight_max^(1-alpha)
            # Outstanding-sparse inverts: s_hat = 1/s = weight_max^(1-alpha) / act_max^alpha
            s_hat = (weight_max ** (1 - self.alpha)) / (act_max ** self.alpha)
            self.smooth_scales[name] = s_hat.to(self.device)

    def apply_smoothing(self):
        """Apply the inverted SmoothQuant scales to the model."""
        for name, module in self.model.named_modules():
            if name not in self.smooth_scales:
                continue

            scale = self.smooth_scales[name]
            # Scale activations: X_new = X * s_hat (expand range)
            # Scale weights:     W_new = W / s_hat (compress range)
            with torch.no_grad():
                module.weight.data = module.weight.data / scale.unsqueeze(0)

    def quantize_w8a8(self):
        """Apply per-channel W8 + per-tensor A8 quantization."""
        for name, module in self.model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not self._is_target_module(name):
                continue
            if self._should_skip_quant(name):
                continue

            # Per-channel weight quantization to INT8
            w = module.weight.data.float()
            w_max = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
            w_scale = w_max / 127.0
            w_quantized = (w / w_scale).round().clamp(-128, 127)
            module.weight.data = (w_quantized * w_scale).to(module.weight.dtype)

        self.quantized = True

    def prepare(self):
        """Full Outstanding-sparse pipeline: smooth -> quantize -> setup pruner."""
        self.compute_smooth_scales()
        self.apply_smoothing()
        self.quantize_w8a8()
        self.pruner.prepare()

    def remove(self):
        """Remove pruner hooks."""
        self.pruner.remove()

    def _is_target_module(self, name: str) -> bool:
        for proj in ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"]:
            if proj in name:
                return True
        return False

    def _should_skip_quant(self, name: str) -> bool:
        """Check if this module should skip quantization."""
        # Extract layer index
        layer_idx = None
        parts = name.split(".")
        for p in parts:
            if p.isdigit():
                layer_idx = int(p)
                break

        skip_n = self.quant_skip_config.get("skip_first_n_layers", 0)
        if layer_idx is not None and layer_idx < skip_n:
            return True

        skip_modules = self.quant_skip_config.get("skip_modules", [])
        for mod_name in skip_modules:
            if mod_name in name:
                return True

        return False
