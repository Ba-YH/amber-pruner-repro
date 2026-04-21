"""
Extended Outstanding-sparse runner (feat/w4a8-and-24-fastpath branch).

Adds three knobs on top of run_outstanding_sparse.py:
  --weight-bits {4,8}       (W4A8 vs W8A8)
  --weight-group-size INT   (default 128 for W4, unused for W8)
  --use-fastpath            (try PyTorch SparseSemiStructured path for 2:4)
  --benchmark               (also measure TTFT + decode throughput)

Usage:
  python scripts/run_outstanding_sparse_ext.py \\
      --model /data/models/Llama-3.1-8B-Instruct \\
      --n 2 --m 4 --variant all \\
      --weight-bits 4 --use-fastpath --benchmark \\
      --eval-tasks rte arc_challenge piqa \\
      --output results/w4a8_24/llama3.1-8b/run.json
"""

import argparse
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from amber_pruner import OutstandingSparse
from amber_pruner.eval_utils import (
    load_model_and_tokenizer,
    get_calibration_dataloader,
    save_results,
)
from amber_pruner.perf import benchmark_suite


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--m", type=int, default=4)
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--scoring", type=str, default="robust_norm",
                   choices=["naive_topk", "wanda_like", "robust_norm"])
    p.add_argument("--variant", type=str, default="all",
                   choices=["naive", "ls", "all"])
    p.add_argument("--weight-bits", type=int, default=8, choices=[4, 8])
    p.add_argument("--weight-group-size", type=int, default=None,
                   help="default 128 for W4, unused for W8")
    p.add_argument("--activation-bits", type=int, default=8, choices=[4, 8])
    p.add_argument("--use-fastpath", action="store_true",
                   help="try PyTorch SparseSemiStructuredTensor for 2:4 matmul")
    p.add_argument("--benchmark", action="store_true",
                   help="measure TTFT + prefill/decode throughput")
    p.add_argument("--bench-prefill-lengths", type=int, nargs="+",
                   default=[128, 512, 2048])
    p.add_argument("--bench-decode-tokens", type=int, default=64)
    p.add_argument("--bench-batch-size", type=int, default=1)
    p.add_argument("--calib-samples", type=int, default=50)
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--eval-tasks", type=str, nargs="+",
                   default=["arc_challenge", "arc_easy", "boolq", "mmlu",
                            "openbookqa", "piqa", "rte", "winogrande"])
    p.add_argument("--skip-eval", action="store_true",
                   help="only run benchmark, not lm-eval")
    return p.parse_args()


def main():
    args = parse_args()

    print(f"Loading model: {args.model}")
    model, tokenizer = load_model_and_tokenizer(args.model)

    # Map --variant the same way run_amber_pruner.py does.
    if args.variant == "naive":
        scoring = "naive_topk"
        skip_config = {
            "always_skip_modules": ["k_proj", "v_proj"],
            "always_prune_modules": ["q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "selective_skip_layers": {},
        }
    elif args.variant == "ls":
        scoring = "naive_topk"
        skip_config = None
    else:
        scoring = args.scoring
        skip_config = None

    # W4 default group size
    wgs = args.weight_group_size
    if wgs is None and args.weight_bits == 4:
        wgs = 128

    print(f"Preparing calibration data ({args.calib_samples} BoolQ samples)")
    calib_loader = get_calibration_dataloader(
        tokenizer, dataset_name="boolq", num_samples=args.calib_samples
    )

    print(
        f"Outstanding-sparse: n:m={args.n}:{args.m}  scoring={scoring}  "
        f"variant={args.variant}  alpha={args.alpha}  "
        f"W{args.weight_bits}A{args.activation_bits}  group={wgs}  "
        f"fastpath={args.use_fastpath}"
    )
    osparse = OutstandingSparse(
        model=model,
        n=args.n, m=args.m,
        scoring=scoring,
        alpha=args.alpha,
        weight_bits=args.weight_bits,
        activation_bits=args.activation_bits,
        weight_group_size=wgs,
        use_24_fastpath=args.use_fastpath,
        model_name=args.model,
        skip_config=skip_config,
        calibration_data=calib_loader,
        num_calibration_samples=args.calib_samples,
    )
    osparse.prepare()

    output = {
        "model": args.model,
        "sparsity": f"{args.n}:{args.m}",
        "alpha": args.alpha,
        "scoring": scoring,
        "variant": args.variant,
        "weight_bits": args.weight_bits,
        "activation_bits": args.activation_bits,
        "weight_group_size": wgs,
        "use_24_fastpath": args.use_fastpath,
    }

    # --- End-to-end benchmark (optional, before eval so it's not perturbed) ---
    if args.benchmark:
        print("Running perf benchmark (TTFT / decode throughput)...")
        bench = benchmark_suite(
            model, tokenizer,
            prefill_lengths=args.bench_prefill_lengths,
            decode_tokens=args.bench_decode_tokens,
            batch_size=args.bench_batch_size,
            trials=3,
        )
        output["benchmark"] = bench
        print(json.dumps(bench, indent=2))

    # --- Accuracy eval (optional) ---
    if not args.skip_eval:
        print(f"Running lm-eval on tasks: {args.eval_tasks}")
        import lm_eval
        from lm_eval.models.huggingface import HFLM
        lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=1)
        task_results = lm_eval.simple_evaluate(
            model=lm, tasks=args.eval_tasks, batch_size=1,
        )
        output["results"] = task_results["results"]

    # Fastpath dispatch stats (how many calls took the sparse path vs fell back)
    stats = osparse.fastpath_stats()
    if stats is not None:
        output["fastpath_stats"] = stats
        print(f"Fastpath stats: {stats}")

    osparse.remove()
    save_results(output, args.output)
    print("Done!")


if __name__ == "__main__":
    main()
