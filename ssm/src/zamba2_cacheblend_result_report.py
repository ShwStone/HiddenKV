import argparse
import json
import math
import random
from pathlib import Path
from typing import Any


VARIANTS = ["A_Recompute", "B_Linear", "C_Warmup", "D_Adapter"]


def _load_rows(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        return payload["samples"]
    raise ValueError("Unsupported benchmark json format")


def _mean(xs: list[float]) -> float:
    return sum(xs) / max(len(xs), 1)


def _std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _ci95_t(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan")
    if n == 1:
        return xs[0], xs[0]
    m = _mean(xs)
    s = _std(xs)
    z = 1.96
    half = z * s / math.sqrt(n)
    return m - half, m + half


def _bootstrap_ci(xs: list[float], iters: int = 2000, seed: int = 42) -> tuple[float, float]:
    if not xs:
        return float("nan"), float("nan")
    if len(xs) == 1:
        return xs[0], xs[0]
    rng = random.Random(seed)
    means = []
    n = len(xs)
    for _ in range(iters):
        sample = [xs[rng.randrange(n)] for _ in range(n)]
        means.append(_mean(sample))
    means.sort()
    lo = means[int(0.025 * len(means))]
    hi = means[int(0.975 * len(means))]
    return lo, hi


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_samples": len(rows),
        "variants": {},
    }

    for v in VARIANTS:
        ttft = [float(r["variants"][v]["ttft_speedup"]) for r in rows]
        decode = [float(r["variants"][v].get("decode_speedup_vs_ref", float("nan"))) for r in rows]
        retention = [float(r["variants"][v]["quality_retention"]) for r in rows]
        rouge_gt = [float(r["variants"][v]["rouge_vs_ground_truth"]) for r in rows]
        ppl_delta = [float(r["variants"][v]["ppl_delta"]) for r in rows]

        ttft_ci = _bootstrap_ci(ttft)
        retention_ci = _bootstrap_ci(retention)

        out["variants"][v] = {
            "ttft_speedup": {
                "mean": _mean(ttft),
                "std": _std(ttft),
                "ci95_bootstrap": [ttft_ci[0], ttft_ci[1]],
                "ci95_t": list(_ci95_t(ttft)),
            },
            "decode_speedup_vs_ref": {
                "mean": _mean(decode),
                "std": _std(decode),
                "ci95_t": list(_ci95_t(decode)),
            },
            "quality_retention_rouge_vs_ref": {
                "mean": _mean(retention),
                "std": _std(retention),
                "ci95_bootstrap": [retention_ci[0], retention_ci[1]],
                "ci95_t": list(_ci95_t(retention)),
            },
            "rouge_vs_ground_truth": {
                "mean": _mean(rouge_gt),
                "std": _std(rouge_gt),
                "ci95_t": list(_ci95_t(rouge_gt)),
            },
            "ppl_delta": {
                "mean": _mean(ppl_delta),
                "std": _std(ppl_delta),
                "ci95_t": list(_ci95_t(ppl_delta)),
            },
        }

    # Pairwise win rate: quality_retention first, then ttft_speedup as tie-break metric.
    win = {}
    for va in VARIANTS:
        for vb in VARIANTS:
            if va == vb:
                continue
            better = 0
            for r in rows:
                qa = float(r["variants"][va]["quality_retention"])
                qb = float(r["variants"][vb]["quality_retention"])
                ta = float(r["variants"][va]["ttft_speedup"])
                tb = float(r["variants"][vb]["ttft_speedup"])
                if (qa > qb) or (qa == qb and ta > tb):
                    better += 1
            win[f"{va}_vs_{vb}"] = better / max(len(rows), 1)
    out["pairwise_win_rate"] = win

    return out


def render_markdown(summary: dict[str, Any], src_path: str) -> str:
    lines = []
    lines.append("# CacheBlend 风格基准技术报告")
    lines.append("")
    lines.append("## 数据来源")
    lines.append(f"- 原始结果文件: {src_path}")
    lines.append(f"- 样本数量: {summary['n_samples']}")
    lines.append("")
    lines.append("## 方案对比")
    lines.append("| 方案 | TTFT 加速比均值 | TTFT 95% CI（Bootstrap） | 质量保持均值 | 质量 95% CI（Bootstrap） | Decode 加速比均值 | PPL 差值均值 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")

    for v in VARIANTS:
        m = summary["variants"][v]
        ttft = m["ttft_speedup"]
        qr = m["quality_retention_rouge_vs_ref"]
        dec = m["decode_speedup_vs_ref"]
        ppl = m["ppl_delta"]
        lines.append(
            f"| {v} | {ttft['mean']:.4f} | [{ttft['ci95_bootstrap'][0]:.4f}, {ttft['ci95_bootstrap'][1]:.4f}] | "
            f"{qr['mean']:.4f} | [{qr['ci95_bootstrap'][0]:.4f}, {qr['ci95_bootstrap'][1]:.4f}] | {dec['mean']:.4f} | {ppl['mean']:.4f} |"
        )

    lines.append("")
    lines.append("## 四种算法伪代码")
    lines.append("")
    lines.append("### 算法 A: Attention 复用 + Mamba 重算")
    lines.append("```text")
    lines.append("输入: 模型 M, tokenizer T, phase1 快照 S1, Prefix_B, Suffix, 最大生成长度 K")
    lines.append("输出: 生成结果与速度/质量指标")
    lines.append("")
    lines.append("1. 对 (Prefix_B + Suffix) 做一次完整前向，得到 cache_full 与 next_token。")
    lines.append("2. 从 S1 中取出 Suffix 对应的 Attention KV。")
    lines.append("3. 在 cache_full 中保留 Prefix_B 的 KV，并拼接 Suffix 的旧 KV（来自 S1）。")
    lines.append("4. 使用拼接后的 cache 从 next_token 开始解码 K 步。")
    lines.append("5. 统计 TTFT、decode 时间、ROUGE/F1/PPL 等指标并返回。")
    lines.append("```")
    lines.append("")
    lines.append("### 算法 B: 线性传播近似")
    lines.append("```text")
    lines.append("输入: 模型 M, Prefix_A, Prefix_B, Suffix, 最大生成长度 K")
    lines.append("输出: 生成结果与速度/质量指标")
    lines.append("")
    lines.append("1. 分别计算 Prefix_A 与 Prefix_B 的 cache，记状态为 h_A, h_B。")
    lines.append("2. 对每层 recurrent_states 做近似更新: h_B <- h_B + alpha * (h_B - h_A)。")
    lines.append("3. 以更新后的 Prefix_B cache 为起点，逐 token 前推 Suffix。")
    lines.append("4. 继续解码 K 步。")
    lines.append("5. 统计 TTFT、decode 时间、ROUGE/F1/PPL 等指标并返回。")
    lines.append("```")
    lines.append("")
    lines.append("### 算法 C: Warmup 重算 + 余量复用")
    lines.append("```text")
    lines.append("输入: 模型 M, phase1 快照 S1, Prefix_B, Suffix, warmup 比例 r, 最大生成长度 K")
    lines.append("输出: 生成结果与速度/质量指标")
    lines.append("")
    lines.append("1. 计算 Prefix_B 的初始 cache。")
    lines.append("2. 逐 token 前推 Suffix（当前实现中先走完整个 Suffix）。")
    lines.append("3. 设 warmup 长度 k = floor(r * |Suffix|)。")
    lines.append("4. 对每层 Attention KV，保留 Prefix_B + 前 k 个 token，并将后续 token KV 替换为 S1 旧缓存。")
    lines.append("5. 用更新后的 cache 解码 K 步，并统计指标。")
    lines.append("```")
    lines.append("")
    lines.append("### 算法 D: 轻量 State Adapter")
    lines.append("```text")
    lines.append("输入: 模型 M, Prefix_A, Prefix_B, Suffix, 适配器网络 g(.), 最大生成长度 K")
    lines.append("输出: 生成结果与速度/质量指标")
    lines.append("")
    lines.append("1. 分别计算 Prefix_A 与 Prefix_B，得到层状态 h_A, h_B。")
    lines.append("2. 每层构造统计特征 f = [mean(h_A), std(h_A), mean(h_B), std(h_B), mean(delta), std(delta)]。")
    lines.append("3. 用适配器得到门控系数 alpha = g(f)。")
    lines.append("4. 更新状态: h_B <- h_B + alpha * (h_B - h_A)。")
    lines.append("5. 使用更新后 cache 前推 Suffix，再解码 K 步并统计指标。")
    lines.append("```")
    lines.append("")
    lines.append("## 成对胜率")
    lines.append("- 规则: 先比较 quality_retention；若相同，再比较 ttft_speedup。")
    for k, v in sorted(summary["pairwise_win_rate"].items()):
        lines.append(f"- {k}: {v:.3f}")

    lines.append("")
    lines.append("## 说明")
    lines.append("- 本报告为描述性统计；如需显著性检验，可进一步加入配对检验流程。")
    lines.append("- 所有指标先逐样本计算，再做聚合，未使用 pooled-token 近似捷径。")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build scientific report for CacheBlend-style benchmark results")
    parser.add_argument("--input", required=True, type=str)
    parser.add_argument("--output-json", required=True, type=str)
    parser.add_argument("--output-md", required=True, type=str)
    args = parser.parse_args()

    in_path = Path(args.input)
    rows = _load_rows(in_path)
    summary = summarize(rows)

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    md = render_markdown(summary, args.input)
    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")

    print(json.dumps({"summary_json": str(out_json), "summary_md": str(out_md)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
