# Hidden State Cache Validation (PyTorch)

这个项目用于验证一个推理优化想法：

- 基线方案：KV Cache 直接缓存 `K` 和 `V`（常见 MHA，`d_kv = d_hidden`）。
- 对照方案：不缓存 `K/V`，改为缓存 `hidden states`，在每步解码时通过投影矩阵重新计算 `K/V`。

目标是比较两种方案在解码阶段的：

- 显存占用（估算值 + CUDA 实测峰值）
- 延迟（每 token 平均耗时）

## 目录结构

- `src/benchmark_hidden_cache.py`: 核心验证脚本
- `src/e2e_gpt2_cache_injection.py`: 真实模型端到端验证（注入式替换 KV cache 实现）
- `requirements.txt`: 依赖清单

## 环境假设

- Python 3.12
- PyTorch 2.11.0（按需求固定）

> 说明：当前仅创建验证项目，不进行实际运行。

## 安装依赖

```bash
pip install -r requirements.txt
```

## 运行示例

```bash
python src/benchmark_hidden_cache.py \
  --device cuda \
  --dtype float16 \
  --batch-size 4 \
  --hidden-size 2048 \
  --num-heads 16 \
  --prefill-len 1024 \
  --decode-steps 128 \
  --warmup-steps 16
```

如果没有 GPU，可以先用 CPU 做功能验证：

```bash
python src/benchmark_hidden_cache.py --device cpu --dtype float32
```

## 输出说明

脚本会输出：

- 两种方案的 cache 理论占用（MB）
- CUDA 峰值显存（MB，若使用 GPU）
- 平均每 token 解码耗时（ms/token）
- 相对变化百分比（显存与延迟）

## 端到端真实模型验证（注入机制）

新增脚本 `src/e2e_gpt2_cache_injection.py`：

- 使用 Hugging Face GPT-2 系列真实模型（默认 `hf-internal-testing/tiny-random-gpt2`）
- 先运行原生 KV cache 解码路径
- 再通过 monkey-patch 注入方式替换 `GPT2Attention.forward`
- 将每层 cache 从 `(K, V)` 改为 `(hidden_states,)`
- 在每个 decode step 中用投影层按需重建 `K/V`
- 强制使用 `attn_implementation="eager"`，与 GPT2Attention API 对齐
- 在 `transformers==4.46.0` 下采用 GPT-2 的 legacy `past_key_values` tuple 接口（不是 `Cache` 对象接口）
- 对比 prefill 延迟、decode 延迟、cache 大小与 CUDA 峰值显存
- 支持 warmup 预热轮次（独立完整跑 prefill+decode）
- 增加 baseline/injected logits 精度比较（KL 散度）
- 支持将结果写入 TensorBoard
- TensorBoard 包含逐步 decode 耗时曲线（baseline/injected/delta）

运行示例：

```bash
python src/e2e_gpt2_cache_injection.py \
  --model-id hf-internal-testing/tiny-random-gpt2 \
  --device cuda \
  --dtype float16 \
  --batch-size 2 \
  --decode-steps 256 \
  --warmup-runs 1 \
  --tb-logdir runs/hidden_cache_e2e
```

CPU 验证示例：

```bash
python src/e2e_gpt2_cache_injection.py --device cpu --dtype float32
```

TensorBoard 查看示例：

```bash
tensorboard --logdir runs/hidden_cache_e2e
```

## 核心结论预期

当 `d_kv = d_hidden` 且仅考虑 cache 张量本身时：

- `KV cache` 大小约为 `2 * B * T * d_hidden * bytes_per_elem`
- `hidden cache` 大小约为 `1 * B * T * d_hidden * bytes_per_elem`

因此缓存 hidden states 的理论 cache 占用约为基线的一半，但会引入每步额外投影计算，可能增加延迟。该脚本用于量化这个 trade-off。
