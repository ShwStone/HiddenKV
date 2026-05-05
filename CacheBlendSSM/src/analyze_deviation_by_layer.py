"""
Analyze per-layer KV deviation distribution across samples.

Key questions:
1. Does deviation increase with layer depth?
2. Is deviation sparser (more concentrated on few tokens) at shallow layers?
3. How does this compare between Zamba2 (Hybrid) and Qwen (Pure)?
"""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_results(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_gini(values: np.ndarray) -> float:
    """Gini coefficient: 0 = perfectly equal, 1 = maximally unequal."""
    if len(values) == 0 or values.sum() == 0:
        return 0.0
    sorted_vals = np.sort(values)
    n = len(sorted_vals)
    cumsum = np.cumsum(sorted_vals)
    return (n + 1 - 2 * np.sum(cumsum) / cumsum[-1]) / n


def compute_topk_coverage(values: np.ndarray, k_ratio: float = 0.1) -> float:
    """Fraction of total deviation covered by top-k% tokens."""
    total = values.sum()
    if total <= 0:
        return 0.0
    k = max(1, int(np.ceil(len(values) * k_ratio)))
    topk_sum = np.partition(values, -k)[-k:].sum()
    return topk_sum / total


def analyze_model(data: dict, model_name: str):
    """Analyze deviation distribution per layer across all samples."""
    samples = data["per_sample_results"]
    attn_layers = data["attention_layers"]

    # Collect per-sample, per-layer statistics
    layer_stats = {layer: [] for layer in attn_layers}

    for sample in samples:
        dev_summary = sample.get("deviation_summary", {})
        for layer_str, stats in dev_summary.items():
            layer = int(layer_str)
            if layer in attn_layers:
                layer_stats[layer].append(stats)

    results = {}
    for layer in attn_layers:
        stats_list = layer_stats[layer]
        if not stats_list:
            continue

        means = [s["mean"] for s in stats_list]
        maxs = [s["max"] for s in stats_list]
        stds = [s["std"] for s in stats_list]

        results[layer] = {
            "mean_of_mean": float(np.mean(means)),
            "mean_of_max": float(np.mean(maxs)),
            "mean_of_std": float(np.mean(stds)),
            "std_of_mean": float(np.std(means)),
            "n_samples": len(stats_list),
        }

    return results, attn_layers


def plot_deviation_trends(zamba_results, zamba_layers, qwen_results, qwen_layers, output_dir: Path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Mean deviation vs layer depth
    ax = axes[0, 0]
    ax.plot(zamba_layers, [zamba_results[l]["mean_of_mean"] for l in zamba_layers],
            marker="o", label="Zamba2 (Hybrid)", color="tab:blue")
    ax.plot(qwen_layers, [qwen_results[l]["mean_of_mean"] for l in qwen_layers],
            marker="o", label="Qwen2.5-3B (Pure)", color="tab:orange")
    ax.set_title("Mean KV Deviation vs Layer Depth")
    ax.set_xlabel("Attention Layer Index")
    ax.set_ylabel("Mean Deviation (L2)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: Max deviation vs layer depth
    ax = axes[0, 1]
    ax.plot(zamba_layers, [zamba_results[l]["mean_of_max"] for l in zamba_layers],
            marker="o", label="Zamba2 (Hybrid)", color="tab:blue")
    ax.plot(qwen_layers, [qwen_results[l]["mean_of_max"] for l in qwen_layers],
            marker="o", label="Qwen2.5-3B (Pure)", color="tab:orange")
    ax.set_title("Max KV Deviation vs Layer Depth")
    ax.set_xlabel("Attention Layer Index")
    ax.set_ylabel("Max Deviation (L2)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 3: Std deviation vs layer depth (sparsity proxy)
    ax = axes[1, 0]
    ax.plot(zamba_layers, [zamba_results[l]["mean_of_std"] for l in zamba_layers],
            marker="o", label="Zamba2 (Hybrid)", color="tab:blue")
    ax.plot(qwen_layers, [qwen_results[l]["mean_of_std"] for l in qwen_layers],
            marker="o", label="Qwen2.5-3B (Pure)", color="tab:orange")
    ax.set_title("Std of KV Deviation vs Layer Depth")
    ax.set_xlabel("Attention Layer Index")
    ax.set_ylabel("Std Deviation (L2)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 4: Max/Mean ratio (concentration)
    ax = axes[1, 1]
    z_ratio = [zamba_results[l]["mean_of_max"] / max(zamba_results[l]["mean_of_mean"], 1e-8) for l in zamba_layers]
    q_ratio = [qwen_results[l]["mean_of_max"] / max(qwen_results[l]["mean_of_mean"], 1e-8) for l in qwen_layers]
    ax.plot(zamba_layers, z_ratio, marker="o", label="Zamba2 (Hybrid)", color="tab:blue")
    ax.plot(qwen_layers, q_ratio, marker="o", label="Qwen2.5-3B (Pure)", color="tab:orange")
    ax.set_title("Max/Mean Ratio (Deviation Concentration)")
    ax.set_xlabel("Attention Layer Index")
    ax.set_ylabel("Max / Mean")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "deviation_trends.png", dpi=150)
    plt.close(fig)


def generate_markdown(zamba_results, zamba_layers, qwen_results, qwen_layers, output_dir: Path):
    md = "# Experiment 1 Supplement: Per-Layer Deviation Analysis\n\n"
    md += "## Mean Deviation by Layer\n\n"
    md += "| Layer | Zamba2 Mean | Zamba2 Max | Qwen Mean | Qwen Max |\n"
    md += "|-------|------------|-----------|----------|---------|\n"

    for i in range(max(len(zamba_layers), len(qwen_layers))):
        z_layer = zamba_layers[i] if i < len(zamba_layers) else None
        q_layer = qwen_layers[i] if i < len(qwen_layers) else None
        z_mean = f"{zamba_results[z_layer]['mean_of_mean']:.4f}" if z_layer else ""
        z_max = f"{zamba_results[z_layer]['mean_of_max']:.4f}" if z_layer else ""
        q_mean = f"{qwen_results[q_layer]['mean_of_mean']:.4f}" if q_layer else ""
        q_max = f"{qwen_results[q_layer]['mean_of_max']:.4f}" if q_layer else ""
        md += f"| {z_layer if z_layer else '-'} | {z_mean} | {z_max} | {q_mean} | {q_max} |\n"

    md += "\n## Interpretation\n\n"
    md += "- **Mean deviation** measures the average KV error per token at each layer.\n"
    md += "- **Max deviation** captures the worst-case token error.\n"
    md += "- **Max/Mean ratio** indicates how concentrated the deviation is:\n"
    md += "  - High ratio = few tokens dominate the error (sparse, easy to selective recompute)\n"
    md += "  - Low ratio = error spread evenly (dense, harder to selective recompute)\n\n"

    (output_dir / "deviation_analysis.md").write_text(md, encoding="utf-8")


def main():
    base_dir = Path("CacheBlendSSM/runs/exp1_pilot")
    zamba_data = load_results(base_dir / "zamba2" / "exp1_results.json")
    qwen_data = load_results(base_dir / "qwen" / "exp1_results.json")

    zamba_results, zamba_layers = analyze_model(zamba_data, "zamba2")
    qwen_results, qwen_layers = analyze_model(qwen_data, "qwen")

    output_dir = base_dir / "report"
    output_dir.mkdir(exist_ok=True)

    plot_deviation_trends(zamba_results, zamba_layers, qwen_results, qwen_layers, output_dir)
    generate_markdown(zamba_results, zamba_layers, qwen_results, qwen_layers, output_dir)

    print(f"Analysis complete: {output_dir / 'deviation_analysis.md'}")
    print(f"Figure: {output_dir / 'deviation_trends.png'}")

    # Print key stats
    print("\n--- Zamba2 Deviation by Layer ---")
    for layer in zamba_layers:
        r = zamba_results[layer]
        ratio = r["mean_of_max"] / max(r["mean_of_mean"], 1e-8)
        print(f"  Layer {layer:2d}: mean={r['mean_of_mean']:.4f}, max={r['mean_of_max']:.4f}, std={r['mean_of_std']:.4f}, max/mean={ratio:.2f}")

    print("\n--- Qwen Deviation by Layer ---")
    for layer in qwen_layers[:10]:  # Show first 10
        r = qwen_results[layer]
        ratio = r["mean_of_max"] / max(r["mean_of_mean"], 1e-8)
        print(f"  Layer {layer:2d}: mean={r['mean_of_mean']:.4f}, max={r['mean_of_max']:.4f}, std={r['mean_of_std']:.4f}, max/mean={ratio:.2f}")
    print(f"  ... (total {len(qwen_layers)} layers)")


if __name__ == "__main__":
    main()
