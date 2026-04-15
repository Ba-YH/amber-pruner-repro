# Amber Pruner 复现指南

逐步复现 Amber Pruner 论文 (arXiv:2508.02128) 的完整实验。

---

## 前置条件

- **硬件**: 2x NVIDIA H100 80GB (替代原论文的 8x Ascend 910B)
- **OS**: Linux
- **Python**: 3.10+
- **CUDA**: 12.x
- **磁盘空间**: ~100GB (模型权重 + 数据集缓存)

---

## 第一阶段: 环境搭建

### Step 1: 创建 Python 虚拟环境

```bash
cd ~/amber-pruner-repro
python3 -m venv .venv
source .venv/bin/activate
```

### Step 2: 安装依赖

```bash
pip install --upgrade pip
pip install -e ".[dev]"
```

验证安装:
```bash
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}')"
python -c "import transformers; print(f'Transformers {transformers.__version__}')"
python -c "import lm_eval; print(f'lm-eval {lm_eval.__version__}')"
```

### Step 3: 运行单元测试确认核心逻辑正确

```bash
pytest tests/test_sparsity.py -v
```

预期: 所有测试通过。这验证了 N:M mask 生成和三种 scoring 函数的基本正确性。

---

## 第二阶段: 模型下载

### Step 4: 下载模型权重

需要 HuggingFace 访问权限。建议提前下载到本地:

```bash
# LLaMA3.1-8B-Instruct (主力评测模型, ~16GB)
huggingface-cli download meta-llama/Llama-3.1-8B-Instruct

# Qwen2-7B-Instruct (~14GB)
huggingface-cli download Qwen/Qwen2-7B-Instruct

# Qwen3-30B-A3B (MoE, ~60GB, 可选, 需要更多显存)
huggingface-cli download Qwen/Qwen3-30B-A3B
```

> **注意**: LLaMA 模型需要先在 https://huggingface.co/meta-llama 申请访问权限并配置 `huggingface-cli login`。

---

## 第三阶段: 复现 Amber Pruner 核心实验 (Table 1)

论文 Table 1 是最重要的实验表格，包含三个模型在三种稀疏率下的 Zero-shot 评测结果。

### Step 5: 运行 BFloat16 基线

这是所有对比的基准:

```bash
# LLaMA3.1-8B baseline
python scripts/run_baseline.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --eval-tasks arc_challenge arc_easy boolq mmlu openbookqa piqa rte winogrande \
    --output results/zero_shot/llama3_8b_baseline.json

# Qwen2-7B baseline
python scripts/run_baseline.py \
    --model Qwen/Qwen2-7B-Instruct \
    --eval-tasks arc_challenge arc_easy boolq mmlu cmmlu ceval openbookqa piqa rte winogrande \
    --output results/zero_shot/qwen2_7b_baseline.json
```

**对照值 (论文 Table 1)**:
| Model | Avg. |
|---|---|
| LLaMA3.1-8B BFloat16 | 0.6772 |
| Qwen2-7B BFloat16 | 0.7138 |

### Step 6: 运行 Naive top-k 基线 (无 layer skipping, 无 robust-norm)

这是最简单的激活稀疏化方案，作为 Amber Pruner 的下界对比:

```bash
for NM in "2 4" "4 8" "8 16"; do
    read N M <<< "$NM"
    python scripts/run_amber_pruner.py \
        --model meta-llama/Llama-3.1-8B-Instruct \
        --n $N --m $M \
        --variant naive \
        --output results/zero_shot/llama3_8b_naive_${N}_${M}.json
done
```

### Step 7: 运行 Amber Pruner (Layer Skipping only)

```bash
for NM in "2 4" "4 8" "8 16"; do
    read N M <<< "$NM"
    python scripts/run_amber_pruner.py \
        --model meta-llama/Llama-3.1-8B-Instruct \
        --n $N --m $M \
        --variant ls \
        --output results/zero_shot/llama3_8b_amber_ls_${N}_${M}.json
done
```

### Step 8: 运行完整 Amber Pruner (Robust-Norm + Layer Skipping)

```bash
for NM in "2 4" "4 8" "8 16"; do
    read N M <<< "$NM"
    python scripts/run_amber_pruner.py \
        --model meta-llama/Llama-3.1-8B-Instruct \
        --n $N --m $M \
        --variant all \
        --output results/zero_shot/llama3_8b_amber_all_${N}_${M}.json
done
```

**关键检查点 (论文 Table 1, LLaMA3.1-8B, 8:16)**:
| Variant | Avg. | Drop |
|---|---|---|
| Naive top-k | 0.6231 | -5.4% |
| Amber-P (l.s.) | 0.6637 | -1.4% |
| Amber-P (all) | 0.6703 | -0.7% |

### Step 9: 对 Qwen2-7B 重复 Step 6-8

```bash
# 一键运行
bash scripts/run_all_experiments.sh qwen2
```

---

## 第四阶段: 敏感度分析验证 (Appendix D, Figure 6)

### Step 10: 运行敏感度分析

```bash
python scripts/run_sensitivity_analysis.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --n 8 --m 16 \
    --output results/llama3_8b_sensitivity.json

python scripts/run_sensitivity_analysis.py \
    --model Qwen/Qwen2-7B-Instruct \
    --n 8 --m 16 \
    --output results/qwen2_7b_sensitivity.json
```

**预期结果 (论文 Figure 6, 平均敏感度排序)**:
```
down_proj  < q_proj  < gate_proj < up_proj < o_proj
(最低敏感度)                                (最高敏感度)
```

这验证了 Layer Skipping 策略的合理性: 总是剪枝 down_proj, 总是跳过 o_proj 和 up_proj。

---

## 第五阶段: Outstanding-sparse 实验 (Table 2)

### Step 11: 运行 Outstanding-sparse

Outstanding-sparse = Amber Pruner + SmoothQuant W8A8:

```bash
for NM in "2 4" "4 8" "8 16"; do
    read N M <<< "$NM"
    python scripts/run_outstanding_sparse.py \
        --model meta-llama/Llama-3.1-8B-Instruct \
        --n $N --m $M \
        --alpha 0.10 \
        --variant all \
        --output results/zero_shot/llama3_8b_osparse_all_${N}_${M}.json
done
```

**关键检查点 (论文 Table 2, LLaMA3.1-8B, 8:16, O-sparse all)**:
| Metric | Expected |
|---|---|
| Avg. accuracy | 0.6654 |
| Drop vs SQ-W8A8 baseline | -1.1% |

---

## 第六阶段: 生成能力评测 (Table 3)

### Step 12: GSM8K 5-shot

```bash
for NM in "2 4" "4 8" "8 16"; do
    read N M <<< "$NM"
    python scripts/run_amber_pruner.py \
        --model meta-llama/Llama-3.1-8B-Instruct \
        --n $N --m $M --variant all \
        --eval-tasks gsm8k \
        --output results/few_shot/llama3_8b_amber_${N}_${M}_gsm8k.json
done
```

**关键检查点 (LLaMA3.1-8B, 8:16, Amber-P all)**:
- GSM8K: 0.8127 (+0.9% vs baseline, 论文报告)

### Step 13: LongBench

LongBench 需要单独处理长上下文输入。需要实现 `scripts/run_longbench.py` 来:
1. 从 LongBench 数据集加载长文本
2. 使用 Amber Pruner 的 prefill 阶段稀疏化
3. 评测 TriviaQA 等子任务

```bash
# TODO: 实现 LongBench 评测脚本后运行
python scripts/run_longbench.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --n 8 --m 16 --variant all \
    --output results/longbench/llama3_8b_amber_8_16.json
```

---

## 第七阶段: MoE 模型泛化验证 (可选)

### Step 14: Qwen3-30B-A3B

> 注意: 此模型约 60GB, 需要 2x H100 做 tensor parallel。
> Robust-Norm Scoring 不适用于 MoE 模型 (token 动态路由到不同 expert)。

```bash
bash scripts/run_all_experiments.sh qwen3
```

---

## 第八阶段: 结果分析与对比

### Step 15: 汇总结果

所有实验完成后，对比论文 Table 1/2/3 的结果:

```bash
# 用 Python 脚本或 notebook 汇总 results/ 下的 JSON 文件
# 可在 notebooks/ 下创建分析 notebook
```

### 结果对比清单

- [ ] Table 1: Zero-shot (3 模型 x 3 稀疏率 x 3 variant = 27 组)
- [ ] Table 2: Outstanding-sparse Zero-shot (3 模型 x 3 稀疏率 x 3 variant = 27 组)
- [ ] Table 3: Few-shot GSM8K + LongBench
- [ ] Figure 6: 敏感度排序一致性
- [ ] 加速比: 验证 >55% linear computation 被加速

---

## 硬件差异与预期偏差

### 精度复现
由于算法本身是 training-free 的确定性算法，核心逻辑与硬件无关。**精度结果应高度一致** (误差 <0.5%)。可能的细微差异来源:
- BFloat16 运算精度在不同硬件上的微小差异
- `torch.quantile` 等函数的实现差异
- lm-evaluation-harness 版本差异

### 速度复现
**速度不可直接复现**。原因:
- 原论文使用昇腾 910B NPU，其 CANN 框架原生支持 N:M activation sparsity 的 SpMM 加速
- NVIDIA H100 的 Sparse Tensor Core 仅支持 2:4 weight sparsity (Ampere 架构), 不支持运行时的任意 N:M activation sparsity
- 若需在 H100 上测量实际加速，需要:
  - 使用 CUTLASS 编写自定义 N:M SpMM kernel
  - 或使用 Triton 实现 sparse GEMM
  - 这属于进阶工作，不影响精度复现

---

## 时间估算

| 阶段 | 主要内容 | 预计 GPU 时间 |
|---|---|---|
| 第一阶段 | 环境搭建 | 无需 GPU |
| 第二阶段 | 模型下载 | 无需 GPU, 取决于网速 |
| 第三阶段 | Amber Pruner Table 1 | ~8-12h (每组实验 ~30min) |
| 第四阶段 | 敏感度分析 | ~1-2h |
| 第五阶段 | Outstanding-sparse Table 2 | ~8-12h |
| 第六阶段 | GSM8K + LongBench | ~4-6h |
| 第七阶段 | MoE (Qwen3-30B) | ~12-18h (可选) |
| 第八阶段 | 结果分析 | 无需 GPU |

---

## Troubleshooting

### OOM (显存不足)
- LLaMA3.1-8B / Qwen2-7B: 单卡 H100 80GB 即可加载 BFloat16
- Qwen3-30B-A3B: 需要 `device_map="auto"` 分布到 2 张卡
- 如果仍 OOM, 尝试减小 lm_eval 的 batch_size

### lm-eval 任务名不匹配
不同版本的 lm-evaluation-harness 任务名可能不同:
```bash
# 查看可用任务
lm_eval --tasks list
```

### HuggingFace 下载慢
```bash
# 使用镜像
export HF_ENDPOINT=https://hf-mirror.com
```
