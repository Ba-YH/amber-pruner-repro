"""
Run Amber Pruner evaluation on a specified model and sparsity ratio.

Usage:
    python scripts/run_amber_pruner.py \
        --model meta-llama/Llama-3.1-8B-Instruct \
        --n 8 --m 16 \
        --scoring robust_norm \
        --variant all \
        --output results/zero_shot/llama3_8b_8_16.json
"""

import argparse
import torch
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from amber_pruner import AmberPruner
from amber_pruner.eval_utils import load_model_and_tokenizer, save_results


def parse_args():
    parser = argparse.ArgumentParser(description="Run Amber Pruner evaluation")
    parser.add_argument("--model", type=str, required=True, help="HuggingFace model name or path")
    parser.add_argument("--n", type=int, default=8, help="N in N:M sparsity")
    parser.add_argument("--m", type=int, default=16, help="M in N:M sparsity")
    parser.add_argument("--scoring", type=str, default="robust_norm",
                        choices=["naive_topk", "wanda_like", "robust_norm"])
    parser.add_argument("--variant", type=str, default="all",
                        choices=["naive", "ls", "all"],
                        help="naive=naive top-k, ls=layer skipping only, all=full Amber Pruner")
    parser.add_argument("--output", type=str, default="results/amber_pruner_results.json")
    parser.add_argument("--eval-tasks", type=str, nargs="+",
                        default=["arc_challenge", "arc_easy", "boolq", "mmlu",
                                 "openbookqa", "piqa", "rte", "winogrande"])
    parser.add_argument("--eval-framework", type=str, default="lm_eval",
                        choices=["lm_eval"], help="Evaluation framework to use")
    return parser.parse_args()


def run_lm_eval(model, tokenizer, tasks, batch_size=1):
    """Run evaluation using lm-evaluation-harness."""
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)

    task_results = lm_eval.simple_evaluate(
        model=lm,
        tasks=tasks,
        batch_size=batch_size,
    )
    return task_results["results"]


def main():
    args = parse_args()

    print(f"Loading model: {args.model}")
    model, tokenizer = load_model_and_tokenizer(args.model)

    # Determine scoring and skip config based on variant
    if args.variant == "naive":
        scoring = "naive_topk"
        # No layer skipping: prune everything
        skip_config = {
            "always_skip_modules": ["k_proj", "v_proj"],
            "always_prune_modules": ["q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "selective_skip_layers": {},
        }
    elif args.variant == "ls":
        scoring = "naive_topk"
        skip_config = None  # Use paper defaults
    else:  # "all"
        scoring = args.scoring
        skip_config = None

    print(f"Setting up AmberPruner: {args.n}:{args.m}, scoring={scoring}, variant={args.variant}")
    pruner = AmberPruner(
        model=model,
        n=args.n,
        m=args.m,
        scoring=scoring,
        model_name=args.model,
        skip_config=skip_config,
    )
    pruner.prepare()

    accel_ratio = pruner.get_acceleration_ratio()
    print(f"Linear computation acceleration ratio: {accel_ratio:.1%}")

    print(f"Running evaluation on tasks: {args.eval_tasks}")
    results = run_lm_eval(model, tokenizer, args.eval_tasks)

    # Add metadata
    output = {
        "model": args.model,
        "sparsity": f"{args.n}:{args.m}",
        "scoring": scoring,
        "variant": args.variant,
        "acceleration_ratio": accel_ratio,
        "results": results,
    }

    pruner.remove()
    save_results(output, args.output)
    print("Done!")


if __name__ == "__main__":
    main()
