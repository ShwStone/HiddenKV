模型：Zamba2

可参考代码：../ssm/src 目录下代码

实验环境：conda 环境 HiddenKV，已经能够用 transformers 运行 zamba2。

运行代码设置 HF_ENDPOINT=https://hf-mirror.com，能够正确访问 huggingface。

总实验目标：探究可重用文本在 SSM/Attention Hybrid 架构上的缓存复用。


# benchmark 搭建

参考 cacheblend.md 原论文，规模和指标与论文匹配。

目标：先建立与 CacheBlend 论文同口径的“速度-质量”基线，再增加针对 SSM/Attention Hybrid 的机制分析。

## 1) 任务与输入模板

- 任务类型：RAG 风格多段上下文问答（可复用 chunk + 当前 query）。
- 输入模板：`[Chunk1][Chunk2]...[ChunkK][Question]`。
- chunk 长度：先固定 128 token（与论文常见设置一致），再在附加实验中做 256 token 稳健性检查。
- 每条样本的检索 chunk 数：主实验用 K=4、6、8 三档，观察“多 chunk”场景下趋势。

## 2) 模型与对比组

- Hybrid 模型：Zamba2（先用 1.2B，可扩到更大规格）。
- 纯 Attention 模型：Qwen2.5-3B-Instruct。
- 推理策略对比：
	- Full recompute（不复用缓存，质量上限基线）
	- Prefix cache（只复用前缀）
	- Full reuse（直接拼接缓存，不做校正）
	- Selective recompute（后续实现 Hybrid 版本 CacheBlend）

## 3) 指标（与论文口径对齐）

- 速度：TTFT、吞吐（req/s 或 tok/s）、prefill 耗时。
- 质量：
	- QA 任务：F1 / EM
	- 文本生成任务（若补充摘要）：ROUGE-L
- 额外记录：显存占用峰值、cache 命中率、平均复用 chunk 数。

## 4) 数据规模建议（先烟雾测试再正式）

- smoke：N=20（只验证流程和统计管线）
- pilot：N=100（用于调参和可视化）
- report：N=500（正式对比，生成主结论）
- 随机种子：`2026`，固定并写入结果元数据。

## 5) 输出产物规范

- 每次运行保存：
	- 明细 JSON（逐样本）
	- summary JSON（均值/方差/分位数）
	- markdown 报告（结论 + 图表路径 + 配置）
- 目录建议：`ssm/runs/<experiment_name>/phase{1,2,3}`，与现有 runs 结构一致。

## 6) 环境与可复现实验约束

- conda 环境：HiddenKV
- `HF_ENDPOINT=https://hf-mirror.com`
- 固定 dtype/device（例如 bfloat16/cuda），在报告中显式记录。
- 若模型 OOM，优先减 batch 或样本长度，不改变指标定义。

# 实验一

阅读 cacheblend.md 原论文。调研并了解原论文方法能够 work 的核心假设是：attetion 层之间需要重计算的 token 偏差不大。

则第一个关键实验是：在混合架构下，被 SSM 块隔开的 attention 层，需要重计算的 token 差别仍然不大吗？

需要设计一个实验对比纯 attention 模型和混构模型是否有类似的层间 token 相似性。选取 Zamba2 和 Qwen2.5-3B-Instruct。

详细实验方案如下：

## 实验目标

验证 CacheBlend 关键假设在 Hybrid 架构中的可迁移性：

- 假设 H1：在 Zamba2 中，即使 Attention 层之间隔着 SSM 块，“需要重计算的高偏差 token 集合”在相邻 Attention 层之间仍保持较高相似性。
- 对照 H0：这种层间相似性在 Hybrid 中明显弱于纯 Attention（Qwen2.5-3B），导致按上一层选 token 的策略失效。

## 实验对象与层配对

- Qwen2.5-3B-Instruct：选相邻 Attention 层 `(l, l+1)`。
- Zamba2：选“相邻 Attention 观测点”，即 `(Attn_i, Attn_{i+1})`，其中中间可能穿过 1+ SSM block。
- 只统计可比的 Attention 输出位置，不把 SSM 层本身纳入 HKVD 选点。

## 核心定义（可直接写进代码）

给定样本 x、层 l、token j：

- 先构造两种 cache：
	- `KV_full(l,j)`：完整 prefill 结果
	- `KV_reuse(l,j)`：复用但不重算的结果（full reuse 场景）
- 定义 token 偏差分数：
	- `d_l(j) = ||KV_reuse(l,j) - KV_full(l,j)||_2`
- 在层 l 取 Top-r% token 组成 HKVD 集合 `S_l(r)`。

重点比较 `S_l(r)` 与 `S_{l+1}(r)` 的相似性。

## 评估指标

- Set overlap：`Jaccard(S_l, S_{l+1})`
- 排名相关：在共同 token 上的 Spearman 相关
- Top-k 命中率：`Hit@k = |Topk_l ∩ Topk_{l+1}| / k`
- 稳健性：不同 r（5%、10%、15%、20%）下的曲线面积 AUC

## 数据与采样

- 样本来源：优先沿用现有 RAG/Alpaca 风格构造，保证“多 chunk + query”。
- 每模型采样：
	- smoke: 20
	- pilot: 100
	- report: 300~500
- 每样本长度控制：总上下文 1k~4k tokens 分桶统计（短/中/长）。

## 过程设计

1. 对每条样本，运行 full prefill，抓取每个 Attention 观测层的 KV。
2. 对同一样本，运行 full reuse（仅位置对齐，不做 selective recompute），抓取对应 KV。
3. 计算各层 token 偏差 `d_l(j)`，生成 HKVD 集合与排名。
4. 逐层对计算 Jaccard / Spearman / Hit@k。
5. 在样本维度与层维度汇总，得到模型级分布（均值、P25/P50/P75）。

## 结果判定标准（建议）

- 若 Zamba2 在主工作点 `r=10%/15%` 下：
	- Jaccard 中位数仅比 Qwen 低不超过 15%
	- 且 Hit@k 降幅不超过 10%
	- 则认为“层间可追踪性仍在”，可推进 Hybrid-CacheBlend。
- 若显著低于阈值，则需要转向“跨层自适应重选 token”而非直接沿用上一层 token。

## 建议补充图表

- 图1：两模型的 Jaccard vs 层深曲线（多条 r）
- 图2：Hit@k 箱线图（Qwen vs Zamba2）
- 图3：不同上下文长度桶下的相似性退化趋势

## 与后续实验衔接

- 若实验一通过：进入实验二，实现 Hybrid selective recompute 原型并做 TTFT-质量折中曲线。
- 若实验一不通过：优先验证两种替代策略：
	- 每隔 m 层重选一次 HKVD
	- 在 SSM 输出后追加轻量校正打分器


```python
Layer i:

O[i-1] : h*N

K[1] = Pk[1] @ O[1 - 1]: h*N
V[1] = Pv[1] @ O[1 - 1]
Q[1] = Pq[1] @ O[1 - 1]

Attn = softmax(QK^T)/d V

O_full[1]: selective tokens, 

O_single[1]:every token



```