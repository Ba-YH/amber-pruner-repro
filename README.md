[中文版](README_zh.md) | **English**

# Amber Pruner Reproduction

> **Paper**: "Amber Pruner: Leveraging N:M Activation Sparsity for Efficient Prefill in Large Language Models" (An et al., 2025, [arXiv:2508.02128](https://arxiv.org/abs/2508.02128))

Reproduction of the Amber Pruner algorithm and Outstanding-sparse framework on **NVIDIA H100** GPUs, adapted from the original Ascend 910B platform.

## Paper Summary

Amber Pruner is a **training-free** N:M activation sparsity method for accelerating the **prefill stage** of LLM inference. Key components:

| Component | Description |
|---|---|
| **N:M Activation Sparsity** | Structured pruning: retain N out of every M consecutive activation elements |
| **Robust-Norm Scoring** | Weight-aware scoring with outlier removal + normalization for better mask selection |
| **Layer Skipping** | Sensitivity-guided strategy to skip pruning on sensitive modules (o_proj, up_proj, etc.) |
| **Outstanding-sparse** | Integration with SmoothQuant W8A8 quantization using inverted scaling |

Supported sparsity ratios: **2:4**, **4:8**, **8:16**

## Project Structure

```
amber-pruner-repro/
├── amber_pruner/                  # Core library
│   ├── __init__.py
│   ├── pruner.py                  # Main pruning engine (hook-based)
│   ├── scoring.py                 # Scoring: naive_topk, wanda_like, robust_norm
│   ├── sparsity.py                # N:M mask generation and application
│   ├── sensitivity.py             # Layer sensitivity analysis + skip strategy
│   ├── outstanding_sparse.py      # Amber Pruner + W8A8 SmoothQuant
│   └── eval_utils.py              # Model loading & eval helpers
├── scripts/                       # Experiment scripts
│   ├── run_baseline.py            # BFloat16 baseline evaluation
│   ├── run_amber_pruner.py        # Amber Pruner evaluation
│   ├── run_outstanding_sparse.py  # Outstanding-sparse evaluation
│   ├── run_sensitivity_analysis.py# Sensitivity analysis
│   └── run_all_experiments.sh     # Run all experiments end-to-end
├── configs/                       # Model-specific configs (YAML)
│   ├── llama3_8b.yaml
│   ├── qwen2_7b.yaml
│   └── qwen3_30b.yaml
├── tests/                         # Unit tests
│   └── test_sparsity.py
├── results/                       # Experiment results (gitignored)
│   ├── zero_shot/
│   ├── few_shot/
│   └── longbench/
├── notebooks/                     # Analysis notebooks
├── calibration_data/              # Calibration cache
├── requirements.txt
├── pyproject.toml
├── REPRODUCTION_GUIDE.md          # Step-by-step reproduction guide (Chinese)
└── README.md
```

## Models

| Model | Type | Params | Notes |
|---|---|---|---|
| LLaMA3.1-8B-Instruct | Dense | 8B | Primary evaluation model |
| Qwen2-7B-Instruct | Dense | 7B | Chinese + English evaluation |
| Qwen3-30B-A3B | MoE | 30B (3B active) | MoE generalization test |

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/Ba-YH/amber-pruner-repro.git
cd amber-pruner-repro
pip install -e ".[dev]"

# 2. Run unit tests
pytest tests/ -v

# 3. Run baseline
python scripts/run_baseline.py \
    --model meta-llama/Llama-3.1-8B-Instruct

# 4. Run Amber Pruner (8:16, full version)
python scripts/run_amber_pruner.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --n 8 --m 16 --variant all

# 5. Run Outstanding-sparse
python scripts/run_outstanding_sparse.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --n 8 --m 16 --alpha 0.10

# 6. Run all experiments for a model
bash scripts/run_all_experiments.sh llama   # or: qwen2, qwen3
```

For the complete step-by-step reproduction guide, see [REPRODUCTION_GUIDE.md](REPRODUCTION_GUIDE.md).

## Hardware Adaptation

The original paper uses **8x Ascend 910B**. This reproduction runs on **NVIDIA H100**.

| Aspect | Original (Ascend 910B) | This Reproduction (H100) |
|---|---|---|
| Hardware | 8x Ascend 910B NPU | 2x NVIDIA H100 80GB |
| N:M SpMM | Native NPU support | No native Sparse Tensor Core support |
| Precision | BFloat16 | BFloat16 |
| Framework | MindSpore / CANN | PyTorch + HuggingFace |

**Key difference**: H100's Sparse Tensor Cores support 2:4 weight sparsity (Ampere-style), but not arbitrary N:M activation sparsity at runtime. This reproduction focuses on **accuracy reproduction**. Latency speedup measurements would require custom CUDA/CUTLASS/Triton kernels.

## Expected Results

### Paper Table 1 — Zero-shot, 8:16 sparsity

| Model | Avg. Accuracy Drop |
|---|---|
| LLaMA3.1-8B (Amber-P all) | -0.7% |
| Qwen2-7B (Amber-P all) | -0.8% |
| Qwen3-30B-A3B (Amber-P l.s.) | -0.4% |

### Paper Table 3 — GSM8K 5-shot, 8:16

| Model | Amber-P (all) |
|---|---|
| LLaMA3.1-8B | 0.8127 (+0.9%) |
| Qwen2-7B | 0.7869 (-0.4%) |

## Reproduction Stages

| Stage | Content | Est. GPU Time |
|---|---|---|
| 1 | Environment setup | - |
| 2 | Model download | - |
| 3 | Table 1: Amber Pruner zero-shot | ~8-12h |
| 4 | Sensitivity analysis | ~1-2h |
| 5 | Table 2: Outstanding-sparse | ~8-12h |
| 6 | Table 3: GSM8K + LongBench | ~4-6h |
| 7 | MoE (Qwen3-30B, optional) | ~12-18h |
| 8 | Result analysis | - |

## Citation

```bibtex
@article{an2025amber,
  title={Amber Pruner: Leveraging N:M Activation Sparsity for Efficient Prefill in Large Language Models},
  author={An, Tai and Cai, Ruwu and Zhang, Yanzhe and Liu, Yang and Chen, Hao and Xie, Pengcheng and Chang, Sheng and Yao, Yiwu and Wang, Gongyi},
  journal={arXiv preprint arXiv:2508.02128},
  year={2025}
}
```

## License

MIT
