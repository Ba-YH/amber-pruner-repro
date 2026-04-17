"""
SmoothQuant-W8A8 baseline (Table 2 baseline) — NO sparsity.

Implements standard SmoothQuant (Xiao et al. 2023) + W8A8 fake-quant:
  - Calibrate per-channel activation max on BoolQ
  - Compute s = max|X|^alpha / max|W|^(1-alpha)  (alpha=0.5 by default)
  - Fold s into the preceding RMSNorm (for q/k/v and gate/up)
  - Per-output-channel W8 fake-quant all target Linears
  - Per-token A8 fake-quant hook on each target Linear at inference

Paper Table 2 LLaMA3.1-8B expected avg: 0.6757  (vs BF16 0.6772, drop ~0.15%).

Usage:
    python scripts/run_smoothquant_baseline.py \\
        --model /data/models/Llama-3.1-8B-Instruct \\
        --alpha 0.5 \\
        --output results/zero_shot/table2/llama3.1-8b/sq_w8a8/0417_1200.json
"""

import argparse
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from amber_pruner import SmoothQuantW8A8
from amber_pruner.eval_utils import (
    load_model_and_tokenizer,
    get_calibration_dataloader,
    save_results,
)


LLAMA_QUANT_SKIP = {
    "skip_first_n_layers": 5,
    "skip_modules": ["down_proj"],
}


def parse_args():
    parser = argparse.ArgumentParser(description="SmoothQuant-W8A8 baseline")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="SmoothQuant alpha (standard SQ default is 0.5)")
    parser.add_argument("--calib-samples", type=int, default=50)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--eval-tasks", type=str, nargs="+",
                        default=["arc_challenge", "arc_easy", "boolq", "mmlu",
                                 "openbookqa", "piqa", "rte", "winogrande"])
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"Loading model: {args.model}")
    model, tokenizer = load_model_and_tokenizer(args.model)

    print(f"Preparing calibration data ({args.calib_samples} BoolQ samples)")
    calib_loader = get_calibration_dataloader(
        tokenizer, dataset_name="boolq",
        num_samples=args.calib_samples,
    )

    # Paper: skip quant for first 5 layers + all down_proj on LLaMA3.1-8B
    skip_cfg = LLAMA_QUANT_SKIP if "llama" in args.model.lower() else {
        "skip_first_n_layers": 0, "skip_modules": ["down_proj"],
    }

    print(f"Applying SmoothQuant-W8A8 (alpha={args.alpha}, "
          f"skip first {skip_cfg['skip_first_n_layers']} layers, "
          f"skip modules={skip_cfg['skip_modules']})")
    sq = SmoothQuantW8A8(
        model=model,
        alpha=args.alpha,
        inverted=False,  # standard SmoothQuant for baseline
        skip_first_n_layers=skip_cfg["skip_first_n_layers"],
        skip_modules=skip_cfg["skip_modules"],
        calibration_data=calib_loader,
        num_calibration_samples=args.calib_samples,
    )
    sq.prepare()

    print(f"Running evaluation on tasks: {args.eval_tasks}")
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=1)
    task_results = lm_eval.simple_evaluate(model=lm, tasks=args.eval_tasks, batch_size=1)

    output = {
        "model": args.model,
        "precision": "smoothquant-w8a8",
        "alpha": args.alpha,
        "sparsity": None,
        "skip_config": skip_cfg,
        "results": task_results["results"],
    }

    sq.remove()
    save_results(output, args.output)
    print("Done!")


if __name__ == "__main__":
    main()
