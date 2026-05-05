"""
Generate cross-layer average Figure 6 from existing JSON results.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_cross_layer_average(json_path: Path, output_dir: Path):
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    ratios = data["ratios"]
    attn_layers = data["attention_layers"]
    model_name = data["model_name"]

    # Compute cross-layer average
    all_curves = []
    for layer_idx in attn_layers:
        all_curves.append(data["layer_mean_curves"][str(layer_idx)])

    all_curves = np.array(all_curves)  # [n_layers, n_ratios]
    cross_layer_mean = all_curves.mean(axis=0)
    cross_layer_std = all_curves.std(axis=0)

    # Normalize: percentage of baseline remaining
    baseline = cross_layer_mean[0]
    pct_remaining = cross_layer_mean / baseline * 100

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    x = [r * 100 for r in ratios]

    ax.plot(
        x,
        cross_layer_mean,
        marker="o",
        color="#1f77b4",
        linewidth=2.5,
        markersize=8,
        label="Cross-layer mean",
    )
    ax.fill_between(
        x,
        cross_layer_mean - cross_layer_std,
        cross_layer_mean + cross_layer_std,
        alpha=0.2,
        color="#1f77b4",
        label="±1 std across layers",
    )

    # Annotate key points
    for i, (xi, yi, pi) in enumerate(zip(x, cross_layer_mean, pct_remaining)):
        if i == 0:
            continue
        if i <= 3 or i == len(x) - 2:
            ax.annotate(
                f"{pi:.1f}%",
                (xi, yi),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
                fontsize=8,
            )

    ax.set_title(
        f"{model_name}: Average Forward Attention Deviation\n(across {len(attn_layers)} attention layers, n={data['num_samples']})",
        fontsize=12,
    )
    ax.set_xlabel("Recompute Ratio (%)", fontsize=11)
    ax.set_ylabel("Forward Attention Deviation (L1)", fontsize=11)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    fig.tight_layout()
    out_path = output_dir / f"figure6_{model_name}_cross_layer_avg.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    # Also save normalized version
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.plot(
        x,
        pct_remaining,
        marker="o",
        color="#2ca02c",
        linewidth=2.5,
        markersize=8,
    )
    for i, (xi, pi) in enumerate(zip(x, pct_remaining)):
        if i == 0:
            continue
        if i <= 4:
            ax2.annotate(
                f"{pi:.1f}%",
                (xi, pi),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
                fontsize=9,
            )

    ax2.set_title(
        f"{model_name}: Normalized Avg Forward Attention Deviation\n(% of baseline, {len(attn_layers)} layers, n={data['num_samples']})",
        fontsize=12,
    )
    ax2.set_xlabel("Recompute Ratio (%)", fontsize=11)
    ax2.set_ylabel("% of Baseline Deviation Remaining", fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(bottom=0, top=105)

    fig2.tight_layout()
    out_path2 = output_dir / f"figure6_{model_name}_cross_layer_norm.png"
    fig2.savefig(out_path2, dpi=150)
    plt.close(fig2)

    # Save data
    output = {
        "model_name": model_name,
        "ratios": ratios,
        "attention_layers": attn_layers,
        "cross_layer_mean": cross_layer_mean.tolist(),
        "cross_layer_std": cross_layer_std.tolist(),
        "pct_remaining": pct_remaining.tolist(),
        "num_samples": data["num_samples"],
    }
    with open(output_dir / f"figure6_{model_name}_cross_layer.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"[{model_name}] Cross-layer avg saved: {out_path}")
    print(f"[{model_name}] Normalized saved: {out_path2}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()

    plot_cross_layer_average(Path(args.json), Path(args.output_dir))


if __name__ == "__main__":
    main()
