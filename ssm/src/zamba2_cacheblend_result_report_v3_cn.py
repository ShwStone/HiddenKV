import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

VARIANTS = ["A_Recompute", "B_Linear", "C_Warmup", "D_Adapter"]


def _load_payload(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return {"samples": payload, "meta": {}}
    if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        payload.setdefault("meta", {})
        return payload
    raise ValueError("Unsupported benchmark json format")


def _mean(xs: list[float]) -> float:
    if not xs:
        return float("nan")
    return sum(xs) / len(xs)


def _std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _bootstrap_ci(xs: list[float], iters: int = 2000, seed: int = 42) -> tuple[float, float]:
    if not xs:
        return float("nan"), float("nan")
    if len(xs) == 1:
        return xs[0], xs[0]
    rng = random.Random(seed)
    n = len(xs)
    means = []
    for _ in range(iters):
        sample = [xs[rng.randrange(n)] for _ in range(n)]
        means.append(_mean(sample))
    means.sort()
    lo = means[int(0.025 * len(means))]
    hi = means[int(0.975 * len(means))]
    return lo, hi


def _finite(xs: list[float]) -> list[float]:
    out = []
    for x in xs:
        if isinstance(x, (int, float)) and not (math.isnan(x) or math.isinf(x)):
            out.append(float(x))
    return out


def _fmt(x: Any, nd: int = 4) -> str:
    if x is None:
        return "N/A"
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return "NaN"
        return f"{x:.{nd}f}"
    return str(x)


def summarize(payload: dict[str, Any]) -> dict[str, Any]:
    rows = payload["samples"]
    out: dict[str, Any] = {
        "n_samples": len(rows),
        "variants": {},
        "pairwise_win_rate": {},
        "integrity": {
            "missing_variant_rows": 0,
            "nan_or_inf_cells": 0,
        },
        "meta": payload.get("meta", {}),
    }

    for r in rows:
        for v in VARIANTS:
            if v not in r.get("variants", {}):
                out["integrity"]["missing_variant_rows"] += 1

    for v in VARIANTS:
        ttft = _finite([float(r["variants"][v].get("ttft_speedup", float("nan"))) for r in rows if v in r.get("variants", {})])
        decode = _finite([float(r["variants"][v].get("decode_speedup_vs_ref", float("nan"))) for r in rows if v in r.get("variants", {})])
        retention = _finite([float(r["variants"][v].get("quality_retention", float("nan"))) for r in rows if v in r.get("variants", {})])
        rouge_gt = _finite([float(r["variants"][v].get("rouge_vs_ground_truth", float("nan"))) for r in rows if v in r.get("variants", {})])
        ppl_delta = _finite([float(r["variants"][v].get("ppl_delta", float("nan"))) for r in rows if v in r.get("variants", {})])

        for series in [ttft, decode, retention, rouge_gt, ppl_delta]:
            if len(series) < len(rows):
                out["integrity"]["nan_or_inf_cells"] += max(len(rows) - len(series), 0)

        ttft_ci = _bootstrap_ci(ttft)
        ret_ci = _bootstrap_ci(retention)

        out["variants"][v] = {
            "ttft_speedup": {
                "mean": _mean(ttft),
                "std": _std(ttft),
                "ci95_bootstrap": [ttft_ci[0], ttft_ci[1]],
                "n": len(ttft),
            },
            "decode_speedup_vs_ref": {
                "mean": _mean(decode),
                "std": _std(decode),
                "n": len(decode),
            },
            "quality_retention_rouge_vs_ref": {
                "mean": _mean(retention),
                "std": _std(retention),
                "ci95_bootstrap": [ret_ci[0], ret_ci[1]],
                "n": len(retention),
            },
            "rouge_vs_ground_truth": {
                "mean": _mean(rouge_gt),
                "std": _std(rouge_gt),
                "n": len(rouge_gt),
            },
            "ppl_delta": {
                "mean": _mean(ppl_delta),
                "std": _std(ppl_delta),
                "n": len(ppl_delta),
            },
        }

    for va in VARIANTS:
        for vb in VARIANTS:
            if va == vb:
                continue
            better = 0
            valid = 0
            for r in rows:
                if va not in r.get("variants", {}) or vb not in r.get("variants", {}):
                    continue
                qa = float(r["variants"][va].get("quality_retention", float("nan")))
                qb = float(r["variants"][vb].get("quality_retention", float("nan")))
                ta = float(r["variants"][va].get("ttft_speedup", float("nan")))
                tb = float(r["variants"][vb].get("ttft_speedup", float("nan")))
                if any(math.isnan(x) or math.isinf(x) for x in [qa, qb, ta, tb]):
                    continue
                valid += 1
                if (qa > qb) or (qa == qb and ta > tb):
                    better += 1
            out["pairwise_win_rate"][f"{va}_vs_{vb}"] = float(better / valid) if valid > 0 else float("nan")

    return out


def _build_findings(summary: dict[str, Any]) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    for v in VARIANTS:
        vv = summary["variants"][v]
        q = float(vv["quality_retention_rouge_vs_ref"]["mean"])
        p = float(vv["ppl_delta"]["mean"])
        t = float(vv["ttft_speedup"]["mean"])

        if not math.isnan(q) and q < 0.90:
            findings.append({
                "severity": "高",
                "title": f"{v} 质量保持明显不足",
                "detail": f"quality_retention 均值={_fmt(q)}，低于 0.90。",
            })
        if not math.isnan(p) and p > 1.0:
            findings.append({
                "severity": "高",
                "title": f"{v} 生成困惑度显著劣化",
                "detail": f"ppl_delta 均值={_fmt(p)}，显示相对参考路径退化明显。",
            })
        if not math.isnan(t) and t < 1.0:
            findings.append({
                "severity": "中",
                "title": f"{v} TTFT 未加速",
                "detail": f"ttft_speedup 均值={_fmt(t)}，低于 1.0。",
            })

    if summary["integrity"]["missing_variant_rows"] > 0:
        findings.append({
            "severity": "高",
            "title": "存在缺失方法结果",
            "detail": f"missing_variant_rows={summary['integrity']['missing_variant_rows']}。",
        })
    if summary["integrity"]["nan_or_inf_cells"] > 0:
        findings.append({
            "severity": "中",
            "title": "存在 NaN/Inf 指标",
            "detail": f"nan_or_inf_cells={summary['integrity']['nan_or_inf_cells']}。",
        })

    if not findings:
        findings.append({
            "severity": "低",
            "title": "未发现硬性完整性错误",
            "detail": "所有方法均有记录，且指标未出现 NaN/Inf。",
        })

    rank = {"高": 0, "中": 1, "低": 2}
    findings.sort(key=lambda x: rank.get(x["severity"], 9))
    return findings


def render_markdown(summary: dict[str, Any], src_path: str) -> str:
    findings = _build_findings(summary)
    lines: list[str] = []
    lines.append("# Zamba2 CacheBlend v3 科学评测技术报告（中文）")
    lines.append("")
    lines.append("## 一、主要发现（按严重度排序）")
    for i, item in enumerate(findings, start=1):
        lines.append(f"{i}. [{item['severity']}] {item['title']}：{item['detail']}")

    lines.append("")
    lines.append("## 二、实验设置与口径")
    lines.append(f"- 原始结果文件: {src_path}")
    lines.append(f"- 样本量: {summary['n_samples']}")
    runtime_cfg = summary.get("meta", {}).get("runtime_config", {})
    model_cfg = summary.get("meta", {}).get("model_config", {})
    dataset_name = summary.get("meta", {}).get("dataset", "N/A")
    scenario = summary.get("meta", {}).get("scenario", "N/A")
    lines.append(f"- 数据集: {dataset_name}")
    lines.append(f"- 场景定义: {scenario}")
    if runtime_cfg:
        lines.append(f"- 运行配置: {json.dumps(runtime_cfg, ensure_ascii=False)}")
    if model_cfg:
        lines.append(f"- 模型配置: {json.dumps(model_cfg, ensure_ascii=False)}")

    lines.append("")
    lines.append("## 三、统计比较表")
    lines.append("| 方法 | TTFT加速均值 | TTFT 95%CI(bootstrap) | Decode加速均值 | 质量保持均值(ROUGE-L对参考) | 质量95%CI | PPLΔ均值 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for v in VARIANTS:
        vv = summary["variants"][v]
        ttft = vv["ttft_speedup"]
        dec = vv["decode_speedup_vs_ref"]
        qr = vv["quality_retention_rouge_vs_ref"]
        ppl = vv["ppl_delta"]
        lines.append(
            f"| {v} | {_fmt(ttft['mean'])} | [{_fmt(ttft['ci95_bootstrap'][0])}, {_fmt(ttft['ci95_bootstrap'][1])}] | "
            f"{_fmt(dec['mean'])} | {_fmt(qr['mean'])} | [{_fmt(qr['ci95_bootstrap'][0])}, {_fmt(qr['ci95_bootstrap'][1])}] | {_fmt(ppl['mean'])} |"
        )

    lines.append("")
    lines.append("## 四、成对胜率")
    lines.append("- 规则: 先比 quality_retention，若相同再比 ttft_speedup。")
    for k in sorted(summary["pairwise_win_rate"].keys()):
        lines.append(f"- {k}: {_fmt(summary['pairwise_win_rate'][k], nd=3)}")

    lines.append("")
    lines.append("## 五、完整性检查")
    integ = summary["integrity"]
    lines.append(f"- missing_variant_rows: {integ['missing_variant_rows']}")
    lines.append(f"- nan_or_inf_cells: {integ['nan_or_inf_cells']}")

    lines.append("")
    lines.append("## 六、局限性与残余风险")
    lines.append("1. 本报告采用描述性统计与 bootstrap 置信区间，未引入显著性检验。")
    lines.append("2. 质量指标以与参考解码路径的 ROUGE-L/F1 与生成路径 PPL 为主，不能完全替代人工评测。")
    lines.append("3. 若出现硬件负载波动，TTFT/Decode 结果会受干扰，建议固定 GPU 独占与重复运行。")

    lines.append("")
    lines.append("## 七、复现实验命令")
    lines.append("```bash")
    lines.append("HF_ENDPOINT=https://hf-mirror.com \\")
    lines.append("HF_HUB_DISABLE_TELEMETRY=1 \\")
    lines.append("HTTP_PROXY=http://127.0.0.1:7890 \\")
    lines.append("HTTPS_PROXY=http://127.0.0.1:7890 \\")
    lines.append("/home/shwstone/.conda/envs/HiddenKV/bin/python ssm/src/zamba2_cacheblend_rag_benchmark_v3.py \\")
    lines.append("  --num-samples 10 --dataset-seed 2026 --max-new-tokens 32 \\")
    lines.append("  --output ssm/runs/zamba2_cacheblend_benchmark_v3_seed2026_n10.json")
    lines.append("")
    lines.append("/home/shwstone/.conda/envs/HiddenKV/bin/python ssm/src/zamba2_cacheblend_result_report_v3_cn.py \\")
    lines.append("  --input ssm/runs/zamba2_cacheblend_benchmark_v3_seed2026_n10.json \\")
    lines.append("  --output-json ssm/runs/zamba2_cacheblend_benchmark_v3_seed2026_n10_summary.json \\")
    lines.append("  --output-md ssm/runs/zamba2_cacheblend_benchmark_v3_seed2026_n10_report.md")
    lines.append("```")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build rigorous Chinese report for CacheBlend v3 benchmark")
    parser.add_argument("--input", required=True, type=str)
    parser.add_argument("--output-json", required=True, type=str)
    parser.add_argument("--output-md", required=True, type=str)
    args = parser.parse_args()

    in_path = Path(args.input)
    payload = _load_payload(in_path)
    summary = summarize(payload)

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(summary, args.input), encoding="utf-8")

    print(json.dumps({"summary_json": str(out_json), "summary_md": str(out_md)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
