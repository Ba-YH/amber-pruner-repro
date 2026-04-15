**中文** | [English](README.md)

# Amber Pruner 复现

> **论文**: "Amber Pruner: Leveraging N:M Activation Sparsity for Efficient Prefill in Large Language Models" (An et al., 2025, [arXiv:2508.02128](https://arxiv.org/abs/2508.02128))

在 **NVIDIA H100** GPU 上复现 Amber Pruner 算法及 Outstanding-sparse 框架，原论文基于昇腾 910B 平台。

## 论文概要

Amber Pruner 是一种**免训练**的 N:M 激活稀疏化方法，专门用于加速 LLM 推理的 **prefill 阶段**。核心组件：

| 组件 | 描述 |
|---|---|
| **N:M 激活稀疏** | 结构化剪枝：每 M 个连续激活元素中保留 N 个 |
| **Robust-Norm 评分** | 带离群值剔除和归一化的权重感知评分机制 |
| **层跳过策略** | 基于敏感度分析，跳过敏感模块 (o_proj, up_proj 等) 的剪枝 |
| **Outstanding-sparse** | 与 SmoothQuant W8A8 量化的联合优化框架 |

支持的稀疏率：**2:4**、**4:8**、**8:16**

## 项目结构

```
amber-pruner-repro/
├── amber_pruner/                  # 核心库
│   ├── __init__.py
│   ├── pruner.py                  # 主剪枝引擎 (基于 forward hook)
│   ├── scoring.py                 # 评分函数：naive_topk, wanda_like, robust_norm
│   ├── sparsity.py                # N:M 掩码生成与应用
│   ├── sensitivity.py             # 层敏感度分析 + 跳过策略
│   ├── outstanding_sparse.py      # Amber Pruner + W8A8 SmoothQuant 联合框架
│   └── eval_utils.py              # 模型加载与评测工具
├── scripts/                       # 实验脚本
│   ├── run_baseline.py            # BFloat16 基线评测
│   ├── run_amber_pruner.py        # Amber Pruner 评测
│   ├── run_outstanding_sparse.py  # Outstanding-sparse 评测
│   ├── run_sensitivity_analysis.py# 敏感度分析
│   └── run_all_experiments.sh     # 一键运行全部实验
├── configs/                       # 模型配置文件 (YAML)
│   ├── llama3_8b.yaml
│   ├── qwen2_7b.yaml
│   └── qwen3_30b.yaml
├── tests/                         # 单元测试
│   └── test_sparsity.py
├── results/                       # 实验结果 (已 gitignore)
│   ├── zero_shot/
│   ├── few_shot/
│   └── longbench/
├── notebooks/                     # 分析笔记本
├── calibration_data/              # 校准数据缓存
├── requirements.txt
├── pyproject.toml
├── REPRODUCTION_GUIDE.md          # 逐步复现指南 (中文)
└── README.md
```

## 评测模型

| 模型 | 类型 | 参数量 | 说明 |
|---|---|---|---|
| LLaMA3.1-8B-Instruct | Dense | 8B | 主力评测模型 |
| Qwen2-7B-Instruct | Dense | 7B | 中英文评测 |
| Qwen3-30B-A3B | MoE | 30B (3B 激活) | MoE 泛化验证 |

## 快速开始

```bash
# 1. 克隆并安装
git clone https://github.com/Ba-YH/amber-pruner-repro.git
cd amber-pruner-repro
pip install -e ".[dev]"

# 2. 运行单元测试
pytest tests/ -v

# 3. 运行基线评测
python scripts/run_baseline.py \
    --model meta-llama/Llama-3.1-8B-Instruct

# 4. 运行 Amber Pruner (8:16 稀疏率, 完整版)
python scripts/run_amber_pruner.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --n 8 --m 16 --variant all

# 5. 运行 Outstanding-sparse
python scripts/run_outstanding_sparse.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --n 8 --m 16 --alpha 0.10

# 6. 一键运行某模型的全部实验
bash scripts/run_all_experiments.sh llama   # 或: qwen2, qwen3
```

完整的逐步复现指南请参见 [REPRODUCTION_GUIDE.md](REPRODUCTION_GUIDE.md)。

## 硬件适配

原论文使用 **8x 昇腾 910B**，本复现在 **NVIDIA H100** 上运行。

| 方面 | 原论文 (昇腾 910B) | 本复现 (H100) |
|---|---|---|
| 硬件 | 8x Ascend 910B NPU | 2x NVIDIA H100 80GB |
| N:M SpMM | NPU 原生支持 | 无原生 Sparse Tensor Core 支持 |
| 精度 | BFloat16 | BFloat16 |
| 框架 | MindSpore / CANN | PyTorch + HuggingFace |

**关键差异**：H100 的 Sparse Tensor Core 支持 2:4 权重稀疏 (Ampere 架构)，但不支持运行时任意 N:M 激活稀疏的 SpMM 加速。本复现聚焦于**精度复现**，速度测量需要自定义 CUDA/CUTLASS/Triton kernel。

## 预期结果

### 论文 Table 1 — Zero-shot, 8:16 稀疏率

| 模型 | 平均精度下降 |
|---|---|
| LLaMA3.1-8B (Amber-P all) | -0.7% |
| Qwen2-7B (Amber-P all) | -0.8% |
| Qwen3-30B-A3B (Amber-P l.s.) | -0.4% |

### 论文 Table 3 — GSM8K 5-shot, 8:16

| 模型 | Amber-P (all) |
|---|---|
| LLaMA3.1-8B | 0.8127 (+0.9%) |
| Qwen2-7B | 0.7869 (-0.4%) |

## 复现阶段

| 阶段 | 内容 | 预计 GPU 时间 |
|---|---|---|
| 1 | 环境搭建 | - |
| 2 | 模型下载 | - |
| 3 | Table 1: Amber Pruner 零样本评测 | ~8-12h |
| 4 | 敏感度分析 | ~1-2h |
| 5 | Table 2: Outstanding-sparse 联合量化评测 | ~8-12h |
| 6 | Table 3: GSM8K + LongBench 生成任务评测 | ~4-6h |
| 7 | MoE 模型验证 (Qwen3-30B, 可选) | ~12-18h |
| 8 | 结果分析 | - |

## 引用

```bibtex
@article{an2025amber,
  title={Amber Pruner: Leveraging N:M Activation Sparsity for Efficient Prefill in Large Language Models},
  author={An, Tai and Cai, Ruwu and Zhang, Yanzhe and Liu, Yang and Chen, Hao and Xie, Pengcheng and Chang, Sheng and Yao, Yiwu and Wang, Gongyi},
  journal={arXiv preprint arXiv:2508.02128},
  year={2025}
}
```

## 许可证

MIT
