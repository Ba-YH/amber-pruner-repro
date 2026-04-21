"""
SmoothQuant + W8A8 fake quantization (LLaMA-style architectures).

Follows the approach of Xiao et al. (2023) and mit-han-lab/smoothquant:

  1. Calibrate on text to gather per-channel activation max statistics.
  2. Compute SmoothQuant scales  s_j = max(|X_{:,j}|)^alpha / max(|W_{:,j}|)^(1-alpha).
     For Outstanding-sparse, set inverted=True which uses  s_hat = 1/s
     (expands the activation range to reveal sparsity patterns).
  3. Fold the scales into the PRECEDING RMSNorm for layers fed by one:
       ln.weight /= s          (absorbs 1/s)
       W        *= s_broadcast (absorbs s along input channel)
     This keeps forward math identical — no runtime X rescaling required.
  4. Per-output-channel INT8 fake-quant the weights (W8).
  5. Register per-token INT8 fake-quant hook on each target Linear (A8).

LLaMA-style architecture mapping:
  - input_layernorm         -> q_proj, k_proj, v_proj  (can fold)
  - post_attention_layernorm-> gate_proj, up_proj      (can fold)
  - o_proj, down_proj: not LN-fed. Default: quantize with W8A8 but do not
    smooth (matches common practice; skip_modules can exclude them entirely).
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple


def fake_quantize_weight(
    weight: torch.Tensor,
    bits: int = 8,
    group_size: Optional[int] = None,
) -> torch.Tensor:
    """Symmetric fake-quant on weights. weight: (dout, din).

    bits=8: per-output-channel (each row gets its own scale) — default.
    bits=4: per-group along the input-channel axis (default group_size=128
            if None is passed in — 4-bit cannot hold a whole din range per
            row without destroying accuracy).
    """
    orig_dtype = weight.dtype
    w = weight.float()
    dout, din = w.shape
    qmax = (1 << (bits - 1)) - 1   # 127 for 8, 7 for 4
    qmin = -(1 << (bits - 1))      # -128 for 8, -8 for 4

    if bits == 4 and group_size is None:
        group_size = 128

    if group_size is not None:
        assert din % group_size == 0, (
            f"din {din} not divisible by group_size {group_size}"
        )
        g = w.view(dout, din // group_size, group_size)
        w_max = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = w_max / qmax
        q = (g / scale).round().clamp(qmin, qmax)
        out = (q * scale).view(dout, din)
    else:
        w_max = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = w_max / qmax
        q = (w / scale).round().clamp(qmin, qmax)
        out = q * scale

    return out.to(orig_dtype)


def fake_quantize_activation(x: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Per-token (last-dim) dynamic symmetric fake-quant on activations."""
    orig_dtype = x.dtype
    x_f = x.float()
    x_max = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))
    scale = x_max / qmax
    q = (x_f / scale).round().clamp(qmin, qmax)
    return (q * scale).to(orig_dtype)


# Backward-compat aliases (main branch code imports these names)
def fake_quantize_per_channel_w8(w):
    return fake_quantize_weight(w, bits=8, group_size=None)


def fake_quantize_per_token_a8(x):
    return fake_quantize_activation(x, bits=8)


class SmoothQuantFakeQuant:
    """Apply SmoothQuant + W8A8 fake quantization to a LLaMA-style model in-place."""

    # Projections fed directly by a RMSNorm — eligible for scale folding.
    _LN_FED = {
        "input_layernorm": ("self_attn", ["q_proj", "k_proj", "v_proj"]),
        "post_attention_layernorm": ("mlp", ["gate_proj", "up_proj"]),
    }
    _OTHER = {
        "self_attn": ["o_proj"],
        "mlp": ["down_proj"],
    }

    def __init__(
        self,
        model: nn.Module,
        alpha: float = 0.5,
        inverted: bool = False,
        weight_bits: int = 8,
        activation_bits: int = 8,
        weight_group_size: Optional[int] = None,
        skip_first_n_layers: int = 0,
        skip_modules: Optional[List[str]] = None,
        calibration_data=None,
        num_calibration_samples: int = 50,
        device: str = "cuda",
    ):
        self.model = model
        self.alpha = alpha
        self.inverted = inverted
        self.weight_bits = weight_bits
        self.activation_bits = activation_bits
        self.weight_group_size = weight_group_size
        self.skip_first_n_layers = skip_first_n_layers
        self.skip_modules = set(skip_modules or [])
        self.calibration_data = calibration_data
        self.num_calibration_samples = num_calibration_samples
        self.device = device

        self.act_max: Dict[int, torch.Tensor] = {}  # id(ln_module) -> per-channel max
        self.hooks: List[torch.utils.hooks.RemovableHandle] = []

    def _layers(self):
        return self.model.model.layers

    def _should_skip(self, layer_idx: int, proj: str) -> bool:
        if layer_idx < self.skip_first_n_layers:
            return True
        return proj in self.skip_modules

    def _ln_fed_groups(self) -> List[Tuple[int, nn.Module, List[Tuple[str, nn.Linear]]]]:
        """For each layer, yield (layer_idx, ln_module, [(proj_name, linear), ...])."""
        groups = []
        for i, layer in enumerate(self._layers()):
            for ln_attr, (parent_attr, projs) in self._LN_FED.items():
                ln = getattr(layer, ln_attr)
                parent = getattr(layer, parent_attr)
                fcs = [
                    (p, getattr(parent, p))
                    for p in projs
                    if not self._should_skip(i, p)
                ]
                if fcs:
                    groups.append((i, ln, fcs))
        return groups

    def _all_target_linears(self) -> List[Tuple[int, str, nn.Linear]]:
        """All Linears to be W8A8-quantized (including non-LN-fed)."""
        out = []
        for i, layer in enumerate(self._layers()):
            for ln_attr, (parent_attr, projs) in self._LN_FED.items():
                parent = getattr(layer, parent_attr)
                for p in projs:
                    if self._should_skip(i, p):
                        continue
                    out.append((i, p, getattr(parent, p)))
            for parent_attr, projs in self._OTHER.items():
                parent = getattr(layer, parent_attr)
                for p in projs:
                    if self._should_skip(i, p):
                        continue
                    out.append((i, p, getattr(parent, p)))
        return out

    # --- Calibration ----------------------------------------------------

    @torch.no_grad()
    def _gather_activation_stats(self):
        if self.calibration_data is None:
            raise ValueError("Calibration data required for SmoothQuant")

        groups = self._ln_fed_groups()
        # One activation-max stat per LN group, since all fcs share the same X.
        def make_hook(ln_id):
            def hook_fn(mod, inputs):
                x = inputs[0]
                flat = x.reshape(-1, x.shape[-1]).abs().amax(dim=0)
                prev = self.act_max.get(ln_id)
                self.act_max[ln_id] = flat if prev is None else torch.max(prev, flat)
            return hook_fn

        stat_hooks = []
        for _, ln, fcs in groups:
            # Hook the first fc's forward-pre: its input is the LN output == shared X
            h = fcs[0][1].register_forward_pre_hook(make_hook(id(ln)))
            stat_hooks.append(h)

        self.model.eval()
        seen = 0
        for batch in self.calibration_data:
            if seen >= self.num_calibration_samples:
                break
            input_ids = batch["input_ids"].to(self.device)
            am = batch.get("attention_mask")
            if am is not None:
                am = am.to(self.device)
            self.model(input_ids=input_ids, attention_mask=am)
            seen += input_ids.size(0)

        for h in stat_hooks:
            h.remove()

    # --- Smoothing (fold into RMSNorm) ----------------------------------

    @torch.no_grad()
    def _apply_smoothing(self):
        """Fold standard SmoothQuant scales into RMSNorm + Linear weights."""
        for layer_idx, ln, fcs in self._ln_fed_groups():
            if id(ln) not in self.act_max:
                continue
            act_max = self.act_max[id(ln)].float().clamp(min=1e-8)

            # Shared per-input-channel weight max across all fcs in this group
            W_concat = torch.cat([fc.weight.data for _, fc in fcs], dim=0)
            w_max = W_concat.abs().amax(dim=0).float().clamp(min=1e-8)

            # Standard SmoothQuant scale; optionally invert for Outstanding-sparse
            s = (act_max ** self.alpha) / (w_max ** (1 - self.alpha))
            if self.inverted:
                s = 1.0 / s
            s = s.clamp(min=1e-5)

            # Fold into RMSNorm: y = weight * normalize(x). After folding:
            #   new weight = weight / s  (applied per-channel along last dim)
            ln_dtype = ln.weight.dtype
            ln.weight.data = (ln.weight.data.float() / s).to(ln_dtype)
            if hasattr(ln, "bias") and ln.bias is not None:
                ln.bias.data = (ln.bias.data.float() / s).to(ln.bias.dtype)

            # Absorb into each Linear's weight along input-channel axis (dim=1)
            for _, fc in fcs:
                w_dtype = fc.weight.dtype
                fc.weight.data = (
                    fc.weight.data.float() * s.unsqueeze(0)
                ).to(w_dtype)

    # --- Weight quantization --------------------------------------------

    @torch.no_grad()
    def _quantize_weights(self):
        """Fake-quant weights on all target Linears.

        W8: per-output-channel (group_size=None)
        W4: per-group along din (group_size=128 by default)
        """
        for _, _, lin in self._all_target_linears():
            lin.weight.data = fake_quantize_weight(
                lin.weight.data,
                bits=self.weight_bits,
                group_size=self.weight_group_size,
            )

    # --- Activation quant hook ------------------------------------------

    def _register_activation_hooks(self):
        """Register per-token A<act_bits> fake-quant as forward-pre-hook."""
        act_bits = self.activation_bits

        def hook_fn(mod, inputs):
            x = inputs[0]
            return (fake_quantize_activation(x, bits=act_bits),) + inputs[1:]

        for _, _, lin in self._all_target_linears():
            h = lin.register_forward_pre_hook(hook_fn)
            self.hooks.append(h)

    # --- Public API -----------------------------------------------------

    def prepare(self):
        """Full SmoothQuant + W8A8 pipeline."""
        self._gather_activation_stats()
        self._apply_smoothing()
        self._quantize_weights()
        self._register_activation_hooks()

    def remove(self):
        """Remove activation quant hooks. Note: weight modifications are NOT reversed."""
        for h in self.hooks:
            h.remove()
        self.hooks.clear()
