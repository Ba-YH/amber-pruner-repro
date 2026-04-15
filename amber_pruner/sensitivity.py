"""
Layer sensitivity analysis for the Layer Skipping strategy.

Measures relative perturbation error to decide which layers/modules
should be skipped (not pruned) to preserve accuracy.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple
from collections import defaultdict
from tqdm import tqdm


def compute_perturbation_error(
    y_original: torch.Tensor,
    y_sparse: torch.Tensor,
    eps: float = 1e-8,
) -> float:
    """
    Relative perturbation error (Equation 8):
      e_q(Y, Y') = ||Y - Y'||_2 / (||Y||_2 + eps)
    """
    diff_norm = (y_original - y_sparse).float().norm(p=2).item()
    orig_norm = y_original.float().norm(p=2).item()
    return diff_norm / (orig_norm + eps)


@torch.no_grad()
def analyze_layer_sensitivity(
    model: nn.Module,
    dataloader,
    n: int,
    m: int,
    scoring_fn,
    device: str = "cuda",
    max_samples: int = 32,
) -> Dict[str, float]:
    """
    Compute average sensitivity score for each linear projection.

    For each linear module, compare the model output with and without
    N:M activation sparsity applied to that module's input.

    Args:
        model: the LLM
        dataloader: calibration data
        n, m: N:M sparsity parameters
        scoring_fn: function(activation, weight) -> scores
        device: device
        max_samples: number of calibration samples
    Returns:
        dict mapping module_name -> average perturbation error
    """
    from .sparsity import generate_nm_mask, apply_nm_sparsity

    model.eval()
    sensitivity_scores = defaultdict(list)

    # Collect target module names (linear projections in attention + MLP)
    target_modules = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            for proj_name in ["q_proj", "k_proj", "v_proj", "o_proj",
                              "gate_proj", "up_proj", "down_proj"]:
                if proj_name in name:
                    target_modules[name] = module
                    break

    sample_count = 0
    for batch in dataloader:
        if sample_count >= max_samples:
            break

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        # Get baseline output
        with torch.no_grad():
            baseline_output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            ).logits

        # Test each module
        for module_name, module in target_modules.items():
            handle = None
            sparse_output = None

            def make_hook(mod_name, mod):
                def hook_fn(module, input, output):
                    x = input[0]
                    scores = scoring_fn(x, mod.weight.data)
                    mask = generate_nm_mask(scores, n, m)
                    sparse_x = apply_nm_sparsity(x, mask)
                    return module(sparse_x) if hasattr(module, 'forward') else output
                return hook_fn

            # Register forward pre-hook to sparsify input
            original_forward = module.forward

            def make_sparse_forward(mod, mod_name):
                def sparse_forward(x):
                    scores = scoring_fn(x, mod.weight.data)
                    mask = generate_nm_mask(scores, n, m)
                    sparse_x = apply_nm_sparsity(x, mask)
                    return nn.functional.linear(sparse_x, mod.weight, mod.bias)
                return sparse_forward

            module.forward = make_sparse_forward(module, module_name)

            with torch.no_grad():
                sparse_out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                ).logits

            module.forward = original_forward

            error = compute_perturbation_error(baseline_output, sparse_out)
            sensitivity_scores[module_name].append(error)

        sample_count += input_ids.size(0)

    # Average across samples
    avg_scores = {
        name: sum(scores) / len(scores)
        for name, scores in sensitivity_scores.items()
    }
    return avg_scores


def get_skip_layers(
    sensitivity_scores: Dict[str, float],
    model_name: str,
) -> Dict[str, List[int]]:
    """
    Return the layers to skip based on the paper's reported configurations.

    For custom models, use sensitivity analysis results to determine skipping.
    """
    # Paper-reported skip configurations
    SKIP_CONFIGS = {
        "llama3.1-8b": {
            "always_skip_modules": ["k_proj", "v_proj", "o_proj", "up_proj"],
            "always_prune_modules": ["down_proj"],
            "selective_skip_layers": {
                "q_proj": [19, 21, 28, 30, 31],
                "gate_proj": [19, 21, 28, 30, 31],
            },
        },
        "qwen2-7b": {
            "always_skip_modules": ["k_proj", "v_proj", "o_proj", "up_proj"],
            "always_prune_modules": ["down_proj"],
            "selective_skip_layers": {
                "q_proj": [0, 6, 23, 26, 27],
                "gate_proj": [0, 6, 23, 26, 27],
            },
        },
        "qwen3-30b-a3b": {
            "always_skip_modules": ["k_proj", "v_proj", "o_proj", "up_proj"],
            "always_prune_modules": ["down_proj"],
            "selective_skip_layers": {
                "q_proj": [41, 46, 47],
                "gate_proj": [41, 46, 47],
            },
        },
    }

    model_key = model_name.lower()
    for key in SKIP_CONFIGS:
        if key in model_key:
            return SKIP_CONFIGS[key]

    # Fallback: use sensitivity scores to determine skipping
    return _auto_skip_from_sensitivity(sensitivity_scores)


def _auto_skip_from_sensitivity(
    sensitivity_scores: Dict[str, float],
    top_k_skip: int = 5,
) -> Dict[str, List[int]]:
    """
    Automatically determine skip layers from sensitivity analysis.
    Modules with highest sensitivity are skipped.
    """
    # Group by module type
    module_groups = defaultdict(list)
    for name, score in sensitivity_scores.items():
        for proj in ["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"]:
            if proj in name:
                # Extract layer index from name
                parts = name.split(".")
                for p in parts:
                    if p.isdigit():
                        layer_idx = int(p)
                        module_groups[proj].append((layer_idx, score))
                        break
                break

    config = {
        "always_skip_modules": ["k_proj", "v_proj", "o_proj", "up_proj"],
        "always_prune_modules": ["down_proj"],
        "selective_skip_layers": {},
    }

    for proj in ["q_proj", "gate_proj"]:
        if proj in module_groups:
            sorted_layers = sorted(module_groups[proj], key=lambda x: -x[1])
            skip_layers = [idx for idx, _ in sorted_layers[:top_k_skip]]
            config["selective_skip_layers"][proj] = sorted(skip_layers)

    return config
