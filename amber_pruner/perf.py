"""
End-to-end latency / throughput benchmark for Amber / Outstanding-sparse runs.

Metrics collected:
  - TTFT (Time To First Token) — prefill latency for a fixed prompt length
  - Prefill throughput (tokens/sec processed during prefill)
  - Decode throughput (tokens/sec for steady-state generation)
  - Per-batch-size scan (optional)

All timings use torch.cuda.Event for GPU-accurate measurement and include
warm-up to stabilize clocks / caches.
"""

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import torch
import torch.nn as nn


@dataclass
class BenchResult:
    prefill_tokens: int
    decode_tokens: int
    batch_size: int
    ttft_ms: float               # median of trials
    prefill_tok_per_s: float     # prefill throughput
    decode_tok_per_s: float      # steady-state decode throughput
    trials: int

    def as_dict(self):
        return asdict(self)


@torch.inference_mode()
def _run_prefill(model, input_ids: torch.Tensor) -> torch.Tensor:
    out = model(input_ids, use_cache=True)
    return out.past_key_values


@torch.inference_mode()
def _run_one_decode(model, last_tok: torch.Tensor, past_kv) -> tuple:
    out = model(last_tok, past_key_values=past_kv, use_cache=True)
    return out.past_key_values


def _sync_event():
    ev = torch.cuda.Event(enable_timing=True)
    ev.record()
    return ev


def benchmark(
    model: nn.Module,
    tokenizer,
    prefill_tokens: int = 512,
    decode_tokens: int = 64,
    batch_size: int = 1,
    trials: int = 3,
    warmup: int = 1,
    device: str = "cuda",
) -> BenchResult:
    """Measure TTFT + prefill/decode throughput.

    The model is called as `model(input_ids, use_cache=True)` for prefill
    and `model(last_tok, past_key_values=...)` for decode — matches HF
    CausalLM API. Any quantization / sparsity hooks and Fast24Linear
    wrappers are exercised as-is.
    """
    model.eval()

    # Build a deterministic prompt of exactly `prefill_tokens` tokens per sample.
    vocab_size = getattr(model.config, "vocab_size", 32000)
    gen = torch.Generator().manual_seed(0)
    input_ids = torch.randint(
        0, vocab_size, (batch_size, prefill_tokens),
        generator=gen, dtype=torch.long,
    ).to(device)

    # --- Warm up (stabilize clocks, kernel compilation, allocator) ---
    for _ in range(max(warmup, 1)):
        pkv = _run_prefill(model, input_ids)
        last = input_ids[:, -1:]
        for _ in range(min(4, decode_tokens)):
            pkv = _run_one_decode(model, last, pkv)
        del pkv
        torch.cuda.synchronize()

    # --- Timed trials ---
    ttft_runs: List[float] = []
    prefill_tps_runs: List[float] = []
    decode_tps_runs: List[float] = []

    for _ in range(trials):
        # --- Prefill timing ---
        torch.cuda.synchronize()
        t0 = _sync_event()
        pkv = _run_prefill(model, input_ids)
        t1 = _sync_event()
        torch.cuda.synchronize()
        prefill_ms = t0.elapsed_time(t1)
        prefill_tok = batch_size * prefill_tokens
        ttft_runs.append(prefill_ms)
        prefill_tps_runs.append(prefill_tok / (prefill_ms / 1000.0))

        # --- Decode timing ---
        last = input_ids[:, -1:]
        t0 = _sync_event()
        for _ in range(decode_tokens):
            pkv = _run_one_decode(model, last, pkv)
        t1 = _sync_event()
        torch.cuda.synchronize()
        decode_ms = t0.elapsed_time(t1)
        decode_tps_runs.append((batch_size * decode_tokens) / (decode_ms / 1000.0))

        del pkv

    def _median(xs):
        xs = sorted(xs)
        n = len(xs)
        return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])

    return BenchResult(
        prefill_tokens=prefill_tokens,
        decode_tokens=decode_tokens,
        batch_size=batch_size,
        ttft_ms=_median(ttft_runs),
        prefill_tok_per_s=_median(prefill_tps_runs),
        decode_tok_per_s=_median(decode_tps_runs),
        trials=trials,
    )


def benchmark_suite(
    model, tokenizer,
    prefill_lengths: List[int] = (128, 512, 2048),
    decode_tokens: int = 64,
    batch_size: int = 1,
    trials: int = 3,
) -> Dict[str, dict]:
    """Run benchmark() across several prefill lengths."""
    results = {}
    for L in prefill_lengths:
        r = benchmark(
            model, tokenizer,
            prefill_tokens=L,
            decode_tokens=decode_tokens,
            batch_size=batch_size,
            trials=trials,
        )
        results[f"prefill_{L}"] = r.as_dict()
    return results
