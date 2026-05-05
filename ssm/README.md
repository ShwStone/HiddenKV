# Zamba2 Mamba Hiddenstates Compressibility

该目录提供一个精简脚本，只做一件事：

- 在 Alpaca 数据集上运行 `Zyphra/Zamba2-1.2B-instruct` 前向推理
- 精确 hook `Zamba2MambaMixer`（SSM 核心模块）输出 hiddenstates
- 分析 hiddenstates 的可压缩性：指数位熵、指数位分布、矩阵秩
- 输出每层 hiddenstates 形状统计，并对前几层生成可视化

## 环境

建议使用已有 conda 环境：`HiddenKV`

```bash
conda activate HiddenKV
pip install -r ssm/requirements.txt
```

## 运行

```bash
python ssm/src/analyze_zamba2_sparsity.py \
  --model-id Zyphra/Zamba2-1.2B-instruct \
  --dataset-name yahma/alpaca-cleaned \
  --dataset-split train \
  --max-samples 64 \
  --batch-size 2 \
  --max-length 512 \
  --device cuda \
  --dtype bfloat16 \
  --num-visualize-layers 4 \
  --visualize-layer-ids 0,1,2,3 \
  --output-dir ssm/runs/zamba2_mamba_hiddenstates
```

## 输出

脚本会写出：

- `ssm/runs/zamba2_mamba_hiddenstates/zamba2_mamba_hiddenstates_compressibility.json`
- 若干可视化 PNG（指数位分布、秩曲线）

结果文件包含：

- `Zamba2MambaMixer` 模块列表（含 layer_idx）
- 每层 hiddenstates 形状（运行中观测到的 shape 计数）
- 每层指数位熵
- 每层指数位分布
- 每层矩阵秩统计（mean/min/max/逐 batch）

## Zamba2 Suffix Caching 实验实现（Phase 1/2/3 + 报告）

新增脚本位于 `ssm/src/`：

- `zamba2_suffix_cache_utils.py`：通用工具（模型加载、cache 快照/恢复、Hook、指标）
- `zamba2_phase1_baseline.py`：状态提取与基线 TTFT/PPL
- `zamba2_phase2_naive_injection.py`：暴力注入与发散评估
- `zamba2_phase3_variants.py`：A/B/C/D 四方案原型
- `zamba2_experiment_runner.py`：统一批量执行
- `zamba2_report_builder.py`：汇总最终 Markdown 报告

### 一键运行全部 Phase

```bash
conda activate HiddenKV

python ssm/src/zamba2_experiment_runner.py \
  --model-id Zyphra/Zamba2-1.2B-instruct \
  --prefix-a "你是一个客服助手。请先阅读以下商品手册摘要。" \
  --prefix-b "你是一个售后工程师。请先阅读以下维修日志摘要。" \
  --suffix "以下是通用产品说明书，请根据内容回答后续问题。" \
  --max-new-tokens 64 \
  --warmup-ratio 0.1 \
  --device cuda \
  --dtype bfloat16 \
  --seed 42
```

### 生成最终报告

```bash
python ssm/src/zamba2_report_builder.py \
  --phase1 ssm/runs/zamba2_suffix_blend/phase1/phase1_metrics.json \
  --phase2 ssm/runs/zamba2_suffix_blend/phase2/phase2_metrics.json \
  --phase3 ssm/runs/zamba2_suffix_blend/phase3/phase3_metrics.json \
  --output ssm/runs/zamba2_suffix_blend/final_report.md
```
