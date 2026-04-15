"""
Run sensitivity analysis to determine layer skipping strategy.

This script computes perturbation errors for each linear projection
and outputs recommended skip configurations.

Usage:
    python scripts/run_sensitivity_analysis.py \
        --model meta-llama/Llama-3.1-8B-Instruct \
        --n 8 --m 16 \
        --output results/sensitivity_llama3_8b.json
"""

import argparse
import torch
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from amber_pruner.sensitivity import analyze_layer_sensitivity, get_skip_layers
from amber_pruner.scoring import robust_norm_score, naive_topk_score
from amber_pruner.eval_utils import load_model_and_tokenizer, get_calibration_dataloader, save_results


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=32)
    parser.add_argument("--output", type=str, default="results/sensitivity.json")
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"Loading model: {args.model}")
    model, tokenizer = load_model_and_tokenizer(args.model)

    print("Preparing calibration data")
    calib_loader = get_calibration_dataloader(tokenizer, num_samples=args.max_samples)

    print(f"Running sensitivity analysis ({args.n}:{args.m})")
    scores = analyze_layer_sensitivity(
        model=model,
        dataloader=calib_loader,
        n=args.n,
        m=args.m,
        scoring_fn=naive_topk_score,
        max_samples=args.max_samples,
    )

    # Aggregate by module type
    from collections import defaultdict
    module_avg = defaultdict(list)
    for name, score in scores.items():
        for proj in ["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"]:
            if proj in name:
                module_avg[proj].append(score)
                break

    print("\n=== Average Sensitivity by Module Type ===")
    for proj, vals in sorted(module_avg.items(), key=lambda x: sum(x[1])/len(x[1])):
        avg = sum(vals) / len(vals)
        print(f"  {proj:12s}: {avg:.4f}")

    # Get recommended skip config
    skip_config = get_skip_layers(scores, args.model)
    print(f"\nRecommended skip config: {json.dumps(skip_config, indent=2)}")

    output = {
        "model": args.model,
        "sparsity": f"{args.n}:{args.m}",
        "per_layer_scores": scores,
        "module_averages": {k: sum(v)/len(v) for k, v in module_avg.items()},
        "recommended_skip_config": skip_config,
    }

    save_results(output, args.output)


if __name__ == "__main__":
    main()
