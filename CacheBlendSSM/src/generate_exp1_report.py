"""
Generate visualization report for Experiment 1 results.
"""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_results(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_metric_series(summary: dict, metric_key: str, sub_key: str | None = None) -> tuple[list[float], list[str]]:
    """Extract metric values and layer pair labels from summary."""
    values = []
    labels = []
    for key in sorted(summary.keys(), key=lambda s: tuple(int(x) for x in s.split("_"))):
        s = summary[key]
        if metric_key not in s:
            continue
        metric = s[metric_key]
        if sub_key is None:
            # Direct metric like spearman: {"mean": ..., "std": ...}
            if isinstance(metric, dict) and "mean" in metric:
                values.append(metric["mean"])
                labels.append(key)
        else:
            # Nested metric like jaccard: {"r10": {"mean": ...}}
            if isinstance(metric, dict) and sub_key in metric and isinstance(metric[sub_key], dict) and "mean" in metric[sub_key]:
                values.append(metric[sub_key]["mean"])
                labels.append(key)
    return values, labels


def plot_jaccard_curves(zamba_data: dict, qwen_data: dict, output_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ratios = ["r5", "r10", "r15", "r20"]
    ratio_labels = ["5%", "10%", "15%", "20%"]

    # Zamba2
    ax = axes[0]
    for ratio, label in zip(ratios, ratio_labels):
        vals, labels = extract_metric_series(zamba_data["summary"], "jaccard", ratio)
        ax.plot(range(len(vals)), vals, marker="o", label=label)
    ax.set_title("Zamba2 (Hybrid): Jaccard vs Layer Pair")
    ax.set_xlabel("Attention Layer Pair Index")
    ax.set_ylabel("Jaccard Similarity")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.legend(title="Top-r%")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    # Qwen
    ax = axes[1]
    for ratio, label in zip(ratios, ratio_labels):
        vals, labels = extract_metric_series(qwen_data["summary"], "jaccard", ratio)
        # Subsample for readability (every 3rd pair)
        subsample = list(range(0, len(vals), 3))
        ax.plot(subsample, [vals[i] for i in subsample], marker="o", label=label)
    ax.set_title("Qwen2.5-3B (Pure): Jaccard vs Layer Pair")
    ax.set_xlabel("Attention Layer Pair Index")
    ax.set_ylabel("Jaccard Similarity")
    ax.legend(title="Top-r%")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    fig.tight_layout()
    fig.savefig(output_dir / "jaccard_comparison.png", dpi=150)
    plt.close(fig)


def plot_spearman_comparison(zamba_data: dict, qwen_data: dict, output_dir: Path):
    fig, ax = plt.subplots(figsize=(10, 5))

    z_vals, z_labels = extract_metric_series(zamba_data["summary"], "spearman")
    q_vals, q_labels = extract_metric_series(qwen_data["summary"], "spearman")

    x_z = np.arange(len(z_vals))
    x_q = np.arange(len(q_vals))

    width = 0.35
    ax.bar(x_z - width/2, z_vals, width, label="Zamba2 (Hybrid)", color="tab:blue")
    ax.bar(x_q + width/2, q_vals, width, label="Qwen2.5-3B (Pure)", color="tab:orange")

    ax.set_title("Spearman Rank Correlation: Adjacent Attention Layers")
    ax.set_xlabel("Layer Pair")
    ax.set_ylabel("Spearman ρ")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    # Show Zamba2 layer labels at bottom
    z_labels_str = [f"{s['layer_a']}→{s['layer_b']}" for s in zamba_data["summary"].values()]
    for i, (xi, val, label) in enumerate(zip(x_z, z_vals, z_labels_str)):
        ax.text(xi, -0.05, label, ha="center", va="top", fontsize=7, color="tab:blue")

    fig.tight_layout()
    fig.savefig(output_dir / "spearman_comparison.png", dpi=150)
    plt.close(fig)


def plot_hit_at_k(zamba_data: dict, qwen_data: dict, output_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    k_values = ["k5", "k10", "k20", "k50"]
    k_labels = ["k=5", "k=10", "k=20", "k=50"]

    for ax, data, title in [
        (axes[0], zamba_data, "Zamba2 (Hybrid)"),
        (axes[1], qwen_data, "Qwen2.5-3B (Pure)"),
    ]:
        for k, label in zip(k_values, k_labels):
            vals, labels = extract_metric_series(data["summary"], "hit_at_k", k)
            ax.plot(range(len(vals)), vals, marker="o", label=label)
        ax.set_title(f"{title}: Hit@k")
        ax.set_xlabel("Attention Layer Pair Index")
        ax.set_ylabel("Hit@k")
        ax.legend(title="Top-k")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)

    fig.tight_layout()
    fig.savefig(output_dir / "hit_at_k_comparison.png", dpi=150)
    plt.close(fig)


def generate_markdown(zamba_data: dict, qwen_data: dict, output_dir: Path):
    z_first = list(zamba_data["summary"].values())[0]
    q_first = list(qwen_data["summary"].values())[0]

    md = f"""# Experiment 1 Report: HKVD Layer Similarity

## Setup
- **Zamba2-1.2B**: 38 layers, 6 attention layers at [5, 11, 17, 23, 29, 35]
- **Qwen2.5-3B**: 36 layers, all attention
- **Samples**: 100 per model
- **Chunks**: 6 per sample, 128 tokens/chunk
- **Datasets**: 2WikiMultihopQA + Musique (50/50)

## Key Findings

### Jaccard Similarity (Top-10% HKVD tokens)
| Model | First Pair | Jaccard@10% |
|-------|-----------|-------------|
| Zamba2 (5→11) | 5_11 | {z_first['jaccard']['r10']['mean']:.3f} |
| Qwen (0→1) | 0_1 | {q_first['jaccard']['r10']['mean']:.3f} |

### Spearman Rank Correlation
| Model | First Pair | Spearman ρ |
|-------|-----------|------------|
| Zamba2 (5→11) | 5_11 | {z_first['spearman']['mean']:.3f} |
| Qwen (0→1) | 0_1 | {q_first['spearman']['mean']:.3f} |

### Hit@10
| Model | First Pair | Hit@10 |
|-------|-----------|--------|
| Zamba2 (5→11) | 5_11 | {z_first['hit_at_k']['k10']['mean']:.3f} |
| Qwen (0→1) | 0_1 | {q_first['hit_at_k']['k10']['mean']:.3f} |

## Interpretation

**Zamba2 (Hybrid)** shows **higher Jaccard and Hit@k** between adjacent attention layers
despite SSM blocks in between. This suggests that the SSM layers' global information mixing
may actually **stabilize** the HKVD token sets across attention layers, rather than disrupting them.

**Qwen (Pure Transformer)** shows lower set overlap but similar Spearman correlation,
indicating that while the ranking of token deviations is consistent, the exact top-r% sets
diverge more between adjacent layers.

## Figures
- ![Jaccard](jaccard_comparison.png)
- ![Spearman](spearman_comparison.png)
- ![Hit@k](hit_at_k_comparison.png)
"""

    (output_dir / "report.md").write_text(md, encoding="utf-8")


def main():
    base_dir = Path("CacheBlendSSM/runs/exp1_pilot")
    zamba_data = load_results(base_dir / "zamba2" / "exp1_results.json")
    qwen_data = load_results(base_dir / "qwen" / "exp1_results.json")

    output_dir = base_dir / "report"
    output_dir.mkdir(exist_ok=True)

    plot_jaccard_curves(zamba_data, qwen_data, output_dir)
    plot_spearman_comparison(zamba_data, qwen_data, output_dir)
    plot_hit_at_k(zamba_data, qwen_data, output_dir)
    generate_markdown(zamba_data, qwen_data, output_dir)

    print(f"Report generated: {output_dir / 'report.md'}")
    print(f"Figures: {list(output_dir.glob('*.png'))}")


if __name__ == "__main__":
    main()
