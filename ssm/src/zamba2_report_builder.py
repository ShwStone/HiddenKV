import argparse
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _fmt(x: Any, nd: int = 4) -> str:
    if x is None:
        return "N/A"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建最终实验报告")
    parser.add_argument("--phase1", type=str, required=True)
    parser.add_argument("--phase2", type=str, required=True)
    parser.add_argument("--phase3", type=str, required=True)
    parser.add_argument("--output", type=str, default="ssm/runs/zamba2_suffix_blend/final_report.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    p1 = _load(Path(args.phase1))
    p2 = _load(Path(args.phase2))
    p3 = _load(Path(args.phase3))

    ref = p3["reference"]
    va = p3["variant_a"]
    vb = p3["variant_b"]
    vc = p3["variant_c"]
    vd = p3["variant_d"]

    report = []
    report.append("# Zamba2 Suffix Caching 实验总报告")
    report.append("")
    report.append("## 1. 实验目标")
    report.append("在 Zamba2 混合 Attention-SSM 架构中，评估在 Prefix 变化时复用/修正 Suffix 缓存状态的可行性。")
    report.append("")
    report.append("## 2. 基线结果 (Phase 1)")
    report.append(f"- TTFT: {_fmt(p1['timing']['ttft_sec'])} sec")
    report.append(f"- Decode 吞吐: {_fmt(p1['timing']['decode_tokens_per_sec'])} tok/s")
    report.append(f"- PPL: {_fmt(p1['quality']['perplexity'])}")
    report.append("")
    report.append("## 3. 暴力注入发散 (Phase 2)")
    report.append("- Prompt PPL（固定 Prefix_B+Suffix 的 teacher-forcing）")
    report.append(f"  - 参考: {_fmt(p2['reference_full']['perplexity'])}")
    report.append(f"  - 注入: {_fmt(p2['naive_injection']['perplexity'])}")
    report.append(f"  - 劣化: {_fmt(p2['quality_degradation']['ppl_delta'])}")
    report.append("- Generation PPL（实际解码路径）")
    report.append(f"  - 参考: {_fmt(p2['reference_full'].get('generation_perplexity'))}")
    report.append(f"  - 注入: {_fmt(p2['naive_injection'].get('generation_perplexity'))}")
    report.append(f"  - 劣化: {_fmt(p2['quality_degradation'].get('generation_ppl_delta'))}")
    report.append(f"- 平均 L2: {_fmt(p2['divergence']['global_mean_l2'])}")
    report.append(f"- 平均 Cosine: {_fmt(p2['divergence']['global_mean_cosine'])}")
    report.append("")
    report.append("## 4. Phase 3 四方案对比")
    report.append(f"- 参考 Generation PPL: {_fmt(ref['perplexity'])}")
    if 'prompt_perplexity' in ref:
        report.append(f"- 参考 Prompt PPL: {_fmt(ref['prompt_perplexity'])}")
    report.append("")
    report.append("| 方案 | PPL | PPL Δ | Rouge-L F1 | F1 | Decode Speedup |")
    report.append("|---|---:|---:|---:|---:|---:|")
    report.append(
        "| A Mamba-Only Recompute | "
        f"{_fmt(va['quality']['ppl'])} | {_fmt(va['quality']['ppl_delta'])} | {_fmt(va['quality']['rouge_l_f1_vs_ref'])} | "
        f"{_fmt(va['quality']['f1_vs_ref'])} | {_fmt(va['speed']['decode_speedup_vs_ref'])} |"
    )
    report.append(
        "| B Linear Propagation | "
        f"{_fmt(vb['quality']['ppl'])} | {_fmt(vb['quality']['ppl_delta'])} | {_fmt(vb['quality']['rouge_l_f1_vs_ref'])} | "
        f"{_fmt(vb['quality']['f1_vs_ref'])} | {_fmt(vb['speed']['decode_speedup_vs_ref'])} |"
    )
    report.append(
        "| C Warm-up Recompute | "
        f"{_fmt(vc['quality']['ppl'])} | {_fmt(vc['quality']['ppl_delta'])} | {_fmt(vc['quality']['rouge_l_f1_vs_ref'])} | "
        f"{_fmt(vc['quality']['f1_vs_ref'])} | {_fmt(vc['speed']['decode_speedup_vs_ref'])} |"
    )
    report.append(
        "| D State Adapter | "
        f"{_fmt(vd['quality']['ppl'])} | {_fmt(vd['quality']['ppl_delta'])} | {_fmt(vd['quality']['rouge_l_f1_vs_ref'])} | "
        f"{_fmt(vd['quality']['f1_vs_ref'])} | {_fmt(vd['speed']['decode_speedup_vs_ref'])} |"
    )
    report.append("")
    report.append("## 5. 结论建议")
    report.append("1. 首先比较 Rouge-L/F1 降幅是否低于 2%。")
    report.append("2. 在满足质量约束后，再比较 TTFT/Decode 加速比，选 Pareto 最优方案。")
    report.append("3. 当前缀差异过大导致质量失稳时，建议自动回退到全量 prefill。")
    report.append("")
    report.append("## 6. 产物索引")
    report.append(f"- Phase1: {args.phase1}")
    report.append(f"- Phase2: {args.phase2}")
    report.append(f"- Phase3: {args.phase3}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(report), encoding="utf-8")
    print(f"[Report] done: {output}")


if __name__ == "__main__":
    main()
