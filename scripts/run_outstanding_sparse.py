"""
Run Outstanding-sparse evaluation (Amber Pruner + W8A8 SmoothQuant).

Usage:
    python scripts/run_outstanding_sparse.py \
        --model meta-llama/Llama-3.1-8B-Instruct \
        --n 8 --m 16 \
        --alpha 0.10 \
        --output results/zero_shot/llama3_8b_osparse_8_16.json
"""

import argparse
import torch
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from amber_pruner import OutstandingSparse
from amber_pruner.eval_utils import (
    load_model_and_tokenizer,
    get_calibration_dataloader,
    save_results,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run Outstanding-sparse evaluation")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--scoring", type=str, default="robust_norm",
                        choices=["naive_topk", "wanda_like", "robust_norm"])
    parser.add_argument("--variant", type=str, default="all",
                        choices=["naive", "ls", "all"])
    parser.add_argument("--calib-samples", type=int, default=50)
    parser.add_argument("--output", type=str, default="results/outstanding_sparse_results.json")
    parser.add_argument("--eval-tasks", type=str, nargs="+",
                        default=["arc_challenge", "arc_easy", "boolq", "mmlu",
                                 "openbookqa", "piqa", "rte", "winogrande"])
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"Loading model: {args.model}")
    model, tokenizer = load_model_and_tokenizer(args.model)

    print(f"Preparing calibration data ({args.calib_samples} samples from BoolQ)")
    calib_loader = get_calibration_dataloader(
        tokenizer, dataset_name="boolq",
        num_samples=args.calib_samples,
    )

    # Map --variant to (scoring, skip_config) the same way run_amber_pruner.py does,
    # so that "naive"/"ls"/"all" actually mean different things here too.
    if args.variant == "naive":
        scoring = "naive_topk"
        skip_config = {
            "always_skip_modules": ["k_proj", "v_proj"],
            "always_prune_modules": ["q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "selective_skip_layers": {},
        }
    elif args.variant == "ls":
        scoring = "naive_topk"
        skip_config = None  # paper defaults
    else:  # "all"
        scoring = args.scoring
        skip_config = None

    print(f"Setting up Outstanding-sparse: {args.n}:{args.m}, alpha={args.alpha}, "
          f"variant={args.variant}, scoring={scoring}")
    osparse = OutstandingSparse(
        model=model,
        n=args.n,
        m=args.m,
        scoring=scoring,
        alpha=args.alpha,
        model_name=args.model,
        skip_config=skip_config,
        calibration_data=calib_loader,
        num_calibration_samples=args.calib_samples,
    )
    osparse.prepare()

    print(f"Running evaluation on tasks: {args.eval_tasks}")
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=1)
    task_results = lm_eval.simple_evaluate(model=lm, tasks=args.eval_tasks, batch_size=1)

    output = {
        "model": args.model,
        "sparsity": f"{args.n}:{args.m}",
        "alpha": args.alpha,
        "scoring": args.scoring,
        "variant": args.variant,
        "results": task_results["results"],
    }

    osparse.remove()
    save_results(output, args.output)
    print("Done!")


if __name__ == "__main__":
    main()
