# Amber Pruner Reproduction

> **Paper / 论文**: "Amber Pruner: Leveraging N:M Activation Sparsity for Efficient Prefill in Large Language Models" (An et al., 2025, [arXiv:2508.02128](https://arxiv.org/abs/2508.02128))

Reproduction of the Amber Pruner algorithm and Outstanding-sparse framework on **NVIDIA H100** GPUs, adapted from the original Ascend 910B platform.

在 **NVIDIA H100** GPU 上复现 Amber Pruner 算法及 Outstanding-sparse 框架，原论文基于昇腾 910B 平台。

---

## Paper Summary / 论文概要

Amber Pruner is a **training-free** N:M activation sparsity method for accelerating the **prefill stage** of LLM inference.

Amber Pruner 是一种**免训练**的 N:M 激活稀疏化方法，专门用于加速 LLM 推理的 **prefill 阶段**。

| Component / 组件 | Description / 描述 |
|---|---|
| **N:M Activation Sparsity** | Structured pruning: retain N out of every M consecutive activation elements / 结构化剪枝：每 M 个连续激活元素中保留 N 个 |
| **Robust-Norm Scoring** | Weight-aware scoring with outlier removal + normalization / 带离群值剔除和归一化的权重感知评分 |
| **Layer Skipping** | Sensitivity-guided strategy to skip pruning on sensitive modules / 基于敏感度分析的层跳过策略 |
| **Outstanding-sparse** | Integration with SmoothQuant W8A8 quantization / 与 SmoothQuant W8A8 量化的联合优化 |

Supported sparsity ratios / 支持的稀疏率: **2:4**, **4:8**, **8:16**

---

## Project Structure / 项目结构

```
amber-pruner-repro/
├── amber_pruner/                  # Core library / 核心库
│   ├── __init__.py
│   ├── pruner.py                  # Main pruning engine / 主剪枝引擎 (hook-based)
│   ├── scoring.py                 # Scoring: naive_topk, wanda_like, robust_norm / 三种评分函数
│   ├── sparsity.py                # N:M mask generation / N:M 掩码生成与应用
│   ├── sensitivity.py             # Layer sensitivity analysis / 层敏感度分析 + 跳过策略
│   ├── outstanding_sparse.py      # Amber Pruner + W8A8 SmoothQuant / 联合量化框架
│   └── eval_utils.py              # Model loading & eval helpers / 模型加载与评测工具
├── scripts/                       # Experiment scripts / 实验脚本
│   ├── run_baseline.py            # BFloat16 baseline / 基线评测
│   ├── run_amber_pruner.py        # Amber Pruner evaluation / Amber Pruner 评测
│   ├── run_outstanding_sparse.py  # Outstanding-sparse evaluation / Outstanding-sparse 评测
│   ├── run_sensitivity_analysis.py# Sensitivity analysis / 敏感度分析
│   └── run_all_experiments.sh     # Run all experiments / 一键运行全部实验
├── configs/                       # Model configs / 模型配置 (YAML)
│   ├── llama3_8b.yaml
│   ├── qwen2_7b.yaml
│   └── qwen3_30b.yaml
├── tests/                         # Unit tests / 单元测试
│   └── test_sparsity.py
├── results/                       # Experiment results / 实验结果 (gitignored)
│   ├── zero_shot/
│   ├── few_shot/
│   └── longbench/
├── notebooks/                     # Analysis notebooks / 分析笔记本
├── calibration_data/              # Calibration cache / 校准数据缓存
├── requirements.txt
├── pyproject.toml
├── REPRODUCTION_GUIDE.md          # Step-by-step guide (中文) / 逐步复现指南
└── README.md
```

---

## Models / 评测模型

| Model / 模型 | Type / 类型 | Params / 参数量 | Notes / 说明 |
|---|---|---|---|
| LLaMA3.1-8B-Instruct | Dense | 8B | Primary model / 主力评测模型 |
| Qwen2-7B-Instruct | Dense | 7B | Chinese + English / 中英文评测 |
| Qwen3-30B-A3B | MoE | 30B (3B active) | MoE generalization / MoE 泛化验证 |

---

## Quick Start / 快速开始

```bash
# 1. Clone and install / 克隆并安装
git clone https://github.com/Ba-YH/amber-pruner-repro.git
cd amber-pruner-repro
pip install -e ".[dev]"

# 2. Run unit tests / 运行单元测试
pytest tests/ -v

# 3. Run baseline / 运行基线评测
python scripts/run_baseline.py \
    --model meta-llama/Llama-3.1-8B-Instruct

# 4. Run Amber Pruner (8:16, full version / 完整版)
python scripts/run_amber_pruner.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --n 8 --m 16 --variant all

# 5. Run Outstanding-sparse / 运行 Outstanding-sparse
python scripts/run_outstanding_sparse.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --n 8 --m 16 --alpha 0.10

# 6. Run all experiments for a model / 一键运行某模型的全部实验
bash scripts/run_all_experiments.sh llama   # or: qwen2, qwen3
```

For the complete step-by-step reproduction guide, see [REPRODUCTION_GUIDE.md](REPRODUCTION_GUIDE.md).

完整的逐步复现指南请参见 [REPRODUCTION_GUIDE.md](REPRODUCTION_GUIDE.md)。

---

## Hardware Adaptation / 硬件适配

The original paper uses **8x Ascend 910B**. This reproduction runs on **NVIDIA H100**.

原论文使用 **8x 昇腾 910B**，本复现在 **NVIDIA H100** 上运行。

| Aspect / 方面 | Original / 原论文 (Ascend 910B) | This Repo / 本复现 (H100) |
|---|---|---|
| Hardware / 硬件 | 8x Ascend 910B NPU | 2x NVIDIA H100 80GB |
| N:M SpMM | Native NPU support / NPU 原生支持 | No native support / 无原生支持 |
| Precision / 精度 | BFloat16 | BFloat16 |
| Framework / 框架 | MindSpore / CANN | PyTorch + HuggingFace |

**Key difference / 关键差异**: H100's Sparse Tensor Cores support 2:4 weight sparsity (Ampere-style), but not arbitrary N:M activation sparsity at runtime. This reproduction focuses on **accuracy reproduction**. Latency speedup measurements would require custom CUDA/CUTLASS/Triton kernels.

H100 的 Sparse Tensor Core 支持 2:4 权重稀疏 (Ampere 架构)，但不支持运行时任意 N:M 激活稀疏的 SpMM 加速。本复现聚焦于**精度复现**，速度测量需要自定义 CUDA/CUTLASS/Triton kernel。

---

## Expected Results / 预期结果

### Paper Table 1 — Zero-shot, 8:16 sparsity

| Model / 模型 | Avg. Accuracy Drop / 平均精度下降 |
|---|---|
| LLaMA3.1-8B (Amber-P all) | -0.7% |
| Qwen2-7B (Amber-P all) | -0.8% |
| Qwen3-30B-A3B (Amber-P l.s.) | -0.4% |

### Paper Table 3 — GSM8K 5-shot, 8:16

| Model / 模型 | Amber-P (all) |
|---|---|
| LLaMA3.1-8B | 0.8127 (+0.9%) |
| Qwen2-7B | 0.7869 (-0.4%) |

---

## Reproduction Stages / 复现阶段

| Stage / 阶段 | Content / 内容 | GPU Time / GPU 时间 |
|---|---|---|
| 1 | Environment setup / 环境搭建 | - |
| 2 | Model download / 模型下载 | - |
| 3 | Table 1: Amber Pruner zero-shot / 零样本评测 | ~8-12h |
| 4 | Sensitivity analysis / 敏感度分析 | ~1-2h |
| 5 | Table 2: Outstanding-sparse / 联合量化评测 | ~8-12h |
| 6 | Table 3: GSM8K + LongBench / 生成任务评测 | ~4-6h |
| 7 | MoE (Qwen3-30B, optional) / MoE 验证 (可选) | ~12-18h |
| 8 | Result analysis / 结果分析 | - |

---

## Citation / 引用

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
