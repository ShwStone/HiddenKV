# 实验 3.0 版本设计方案：SSM 后缀缓存复用 (Suffix Cache Reuse)

基于您描述的场景约束（仅知 Suffix，未知 Prefix，动态 Prefix 长度，极速 Decoding 起动），核心挑战在于 **Zamba2 这类混合架构中，Mamba（SSM）状态具有前向序列依赖性，而 Attention (KV Cache) 具有位置依赖性（RoPE）**。当任意 Prefix 到来时，提前算好的 Suffix 缓存如何与 Prefix 状态完美且快速地“缝合”。

我们将从“计算开销（TTFT时间）”与“性能保留（PPL/准确率）”的权衡出发，设计以下 5 个梯度方案来进行 3.0 版本的基准测试：

---

### 方案 0：Baseline (标准全量重算)
**设计思路**：不做任何 Suffix 内的近似，作为性能（最高准度）和时间（最慢 TTFT）的基线底线。
- **预计算阶段**：不操作，或仅将 Suffix 文本作为普通字符串保存。
- **在线推理阶段 (TTFT 计时开始)**：
  1. 给定已就绪的 Prefix KV 和 Prefix Mamba 状态。
  2. 将 Suffix 视为新的输入，以 Prefix Mamba 状态为初始状态，完整做一次 Suffix 的 Forward 并行计算。
  3. 生成第一颗 Token。
- **预期特征**：无损质量；TTFT 耗时最长，与 $O(|Suffix|)$ 成正比。

### 方案 1：Attention KV 复用 + Mamba 状态重算 (KV Reuse & Mamba Recompute)
**设计思路**：Attention 计算开销大但状态容易嫁接（只需位置旋转），Mamba 计算开销小但必须满足序列依赖性。
- **预计算阶段**：独立跑一遍 Suffix，**仅保存 Suffix 的 K, V 缓存**（假设起始位置为 0）。
- **在线推理阶段 (TTFT 计时开始)**：
  1. 根据 Prefix 的长度，对 Suffix 的 K, V 缓存进行 **RoPE 旋转补偿 (RoPE Rotation Shift)**，使其位置索引加上 `len(prefix)`。
  2. 合并 Prefix 和 Suffix 的 KV 缓存。
  3. 利用 Prefix 的尾部 Mamba 状态，仅让 Suffix 过一遍 Mamba 层和 Attention 的 Q 投影层（跳过 KV 投影计算，去 Attend 全局合体 KV）。
- **预期特征**：质量完全无损；相较于 Baseline 节省了部分 Attention 的显存带宽与计算，TTFT 中等。

### 方案 2：纯缓存嫁接法 (Zero-Recompute Grafting)
**设计思路**：用最大的质量妥协换取绝对的 $O(1)$ 极速 TTFT，考验 Zamba2 中 Attention 弥补 Mamba 状态断层的能力。
- **预计算阶段**：跑一遍 Suffix，保存带位置0的 KV 缓存，以及**Suffix 最后一个 token 的 Mamba 状态 ($h_{suffix\_end}$)**。
- **在线推理阶段 (TTFT 计时开始)**：
  1. 对 Suffix KV 进行 RoPE 补偿，直接拼接与 Prefix 的 KV。
  2. 忽略 Suffix 内部对 Prefix 的依赖，直接简单合并 Prefix 与 Suffix 的 Mamba 状态（例如直接采用 Suffix 的尾状态，或者 $h_{prefix\_end} + h_{suffix\_end}$）。
  3. 不做任何 Suffix 的网络 Forward，**直接开始 Next Token Decoding**。
- **预期特征**：TTFT 极快（仅受限于内存拼接耗时）；质量下降可能较严重（Suffix 未经过 Prefix 洗礼）。

### 方案 3：受限上下文重算 / 预热法 (Prefix-Aware Warmup Recompute)
**设计思路**：Mamba 状态的依赖具有衰减性（指数级遗忘）。不需要重算整个 Suffix，只需要重算 Suffix 开头的一小截就能让 Mamba 状态平滑过渡。
- **预计算阶段**：完整保存 Suffix 的 KV 缓存。
- **在线推理阶段 (TTFT 计时开始)**：
  1. KV 缓存进行 RoPE 旋转并拼接。
  2. 取 Suffix 的**前 $K$ 个 Token (例如 K=64)**，使用 Prefix 的 Mamba 尾状态进行重算（Warmup），更新 Mamba Hidden State。
  3. 丢弃 Suffix 剩余 Token 的 Mamba 重算，直接假定这段 Warmup 已经让 Mamba 状态吸收了足够的 Prefix 上下文。
  4. 恢复剩余的 Suffix 计算或直接跳到 Decoding。
- **预期特征**：TTFT 受限于 $K$（常数级别时间），可以灵活调节 $K$ 来平滑置换 TTFT 和模型困惑度（PPL）。

### 方案 4：SSM 状态线性修正法 (Linear State Shift Approximation) *【进阶研究】*
**设计思路**：利用 Mamba （SSM）内部 $h_t = \bar{A}h_{t-1} + \bar{B}x_t$ 的线性叠加特征，进行数学强修正。
- **预计算阶段**：在计算 Suffix 缓存的基础上，额外累乘并保存 Suffix 全局的转移矩阵属性（或其对角近似量）$\prod \bar{A}^{(suffix)}$。
- **在线推理阶段 (TTFT 计时开始)**：
  1. 用 RoPE 旋转并拼接 KV。
  2. 根据公式推导，Suffix 尾部的真实状态应近似于： $h_{new\_end} \approx h_{old\_end} + \left(\prod \bar{A}^{(suffix)}\right) \cdot h_{prefix\_end}$。
  3. 只做一次向量乘加运算，直接算出修正后的 Mamba Mamba 尾状态，随后无缝启动 Decoding。
- **预期特征**：理论上能以 $O(1)$ 时间复杂度实现几乎无损的 Suffix 状态，是算法理论验证的最核心看点。

---

### 下一步建议 (Autopilot 推进计划)
如果以上方案符合您对 3.0 版本的设想，我建议我们在工程侧分以下几步执行：
1. **构建全新的 3.0 评估框架**：在 `ssm/src` 新建类似于 `zamba2_phase3_suffix_benchmark.py` 的脚本。
2. **抽象 RoPE 旋转算子**：抽离出可以针对 Cache 的 Keys 执行精确 `+ prefix_len` 旋转的代码模块。这不是常规 HuggingFace 的 API，需要定制化 Zamba2 的 Attention 缓存层。
3. **实现核心方案 (0, 1, 2, 3)**：分步实现从Baseline到近似层的代码，然后比较 TTFT 极大缩减的情况下，其长文困惑度 (PPL) 的折损情况。