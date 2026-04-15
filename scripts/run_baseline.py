"""
Run baseline (BFloat16 / SQ-W8A8) evaluation without any sparsity.

Usage:
    python scripts/run_baseline.py \
        --model meta-llama/Llama-3.1-8B-Instruct \
        --output results/zero_shot/llama3_8b_baseline.json
"""

import argparse
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from amber_pruner.eval_utils import load_model_and_tokenizer, save_results


def parse_args():
    parser = argparse.ArgumentParser(description="Run baseline evaluation")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--output", type=str, default="results/zero_shot/baseline.json")
    parser.add_argument("--eval-tasks", type=str, nargs="+",
                        default=["arc_challenge", "arc_easy", "boolq", "mmlu",
                                 "openbookqa", "piqa", "rte", "winogrande"])
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"Loading model: {args.model}")
    model, tokenizer = load_model_and_tokenizer(args.model)

    print(f"Running baseline evaluation on tasks: {args.eval_tasks}")
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=1)
    task_results = lm_eval.simple_evaluate(model=lm, tasks=args.eval_tasks, batch_size=1)

    output = {
        "model": args.model,
        "precision": "bfloat16",
        "results": task_results["results"],
    }

    save_results(output, args.output)
    print("Done!")


if __name__ == "__main__":
    main()
