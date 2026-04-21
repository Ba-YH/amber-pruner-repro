"""
SmoothQuant fake-quant baseline (configurable bit-width) — NO sparsity.

Implements standard SmoothQuant (Xiao et al. 2023) + fake-quant:
  - Calibrate per-channel activation max on BoolQ
  - Compute s = max|X|^alpha / max|W|^(1-alpha)  (alpha=0.5 by default)
  - Fold s into the preceding RMSNorm (for q/k/v and gate/up)
  - Per-output-channel (W8) / per-group (W4) weight fake-quant
  - Per-token activation fake-quant hook on each target Linear

Paper Table 2 LLaMA3.1-8B expected avg for W8A8: 0.6757  (vs BF16 0.6772).

Usage (W8A8 baseline):
    python scripts/run_smoothquant_baseline.py \\
        --model /data/models/Llama-3.1-8B-Instruct \\
        --alpha 0.5 --weight-bits 8 \\
        --output results/zero_shot/table2/llama3.1-8b/sq_w8a8/0417_1200.json

Usage (W4A8 baseline):
    python scripts/run_smoothquant_baseline.py \\
        --model /data/models/Llama-3.1-8B-Instruct \\
        --alpha 0.5 --weight-bits 4 --weight-group-size 128 \\
        --output results/w4a8_24/llama3.1-8b/sq_w4a8_baseline/0421_1500.json
"""

import argparse
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from amber_pruner import SmoothQuantFakeQuant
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
    parser = argparse.ArgumentParser(description="SmoothQuant fake-quant baseline")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="SmoothQuant alpha (standard SQ default 0.5)")
    parser.add_argument("--weight-bits", type=int, default=8, choices=[4, 8])
    parser.add_argument("--weight-group-size", type=int, default=None,
                        help="default 128 for W4, unused for W8")
    parser.add_argument("--activation-bits", type=int, default=8, choices=[4, 8])
    parser.add_argument("--calib-samples", type=int, default=50)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--eval-tasks", type=str, nargs="+",
                        default=["arc_challenge", "arc_easy", "boolq", "mmlu",
                                 "openbookqa", "piqa", "rte", "winogrande"])
    return parser.parse_args()


def main():
    args = parse_args()

    # W4 default group size
    wgs = args.weight_group_size
    if wgs is None and args.weight_bits == 4:
        wgs = 128

    print(f"Loading model: {args.model}")
    model, tokenizer = load_model_and_tokenizer(args.model)

    print(f"Preparing calibration data ({args.calib_samples} BoolQ samples)")
    calib_loader = get_calibration_dataloader(
        tokenizer, dataset_name="boolq",
        num_samples=args.calib_samples,
    )

    skip_cfg = LLAMA_QUANT_SKIP if "llama" in args.model.lower() else {
        "skip_first_n_layers": 0, "skip_modules": ["down_proj"],
    }

    tag = f"W{args.weight_bits}A{args.activation_bits}"
    print(f"Applying SmoothQuant-{tag} (alpha={args.alpha}, group={wgs}, "
          f"skip first {skip_cfg['skip_first_n_layers']} layers, "
          f"skip modules={skip_cfg['skip_modules']})")
    sq = SmoothQuantFakeQuant(
        model=model,
        alpha=args.alpha,
        inverted=False,
        weight_bits=args.weight_bits,
        activation_bits=args.activation_bits,
        weight_group_size=wgs,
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
        "precision": f"smoothquant-{tag.lower()}",
        "alpha": args.alpha,
        "weight_bits": args.weight_bits,
        "activation_bits": args.activation_bits,
        "weight_group_size": wgs,
        "sparsity": None,
        "skip_config": skip_cfg,
        "results": task_results["results"],
    }

    sq.remove()
    save_results(output, args.output)
    print("Done!")


if __name__ == "__main__":
    main()
