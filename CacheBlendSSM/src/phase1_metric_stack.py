"""
Phase 1: Establish Evaluation Metric Stack for Hybrid Cache Reuse

For each sample, run multiple context configurations:
  1. full:       [C1, C2, C3, C4, C5, C6, Q] — all chunks + query
  2. prefix_1:   [C1, Q] — only first chunk + query
  3. prefix_2:   [C1, C2, Q] — first two chunks + query
  4. no_context: [Q] — query only

Additionally, for SSM state deviation analysis:
  - For each chunk j, run partial full prefill [C1, ..., Cj] → partial state
  - For each chunk j, run independent prefill [Cj] → independent state
  - Compute ssm_state_dev[j] = L2(partial_state[j] - indep_state[j])

Metrics captured:
  - hidden_state_l2: per-layer output L2 diff vs full
  - ssm_state_l2: per-SSM-layer recurrent_state L2 diff
  - logit_kl: KL divergence of final next-token distribution vs full
  - f1_score: generated answer F1 vs ground truth

Output: JSON with per-sample metrics + correlation analysis.
"""

import argparse
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from dataset_utils import build_experiment_dataset


@dataclass
class Config:
    model_id: str
    model_name: str
    device: str
    dtype: str
    seed: int
    num_samples: int
    num_chunks: int
    max_tokens_per_chunk: int
    output_dir: str
    max_new_tokens: int = 20


def parse_dtype(name: str) -> torch.dtype:
    table = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return table.get(name.lower(), torch.bfloat16)


def load_model_and_tokenizer(cfg: Config):
    dtype = parse_dtype(cfg.dtype)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        trust_remote_code=True,
        dtype=dtype,
        device_map=None,
    )
    model.to(cfg.device)
    model.eval()
    return model, tokenizer


def extract_ssm_states(cache) -> dict[int, dict[str, torch.Tensor]]:
    """Extract conv_states and recurrent_states from all SSM layers in cache."""
    states = {}
    for layer_idx, layer in enumerate(cache.layers):
        layer_states = {}
        if hasattr(layer, "conv_states") and layer.conv_states is not None:
            layer_states["conv_states"] = layer.conv_states.detach().clone().cpu()
        if hasattr(layer, "recurrent_states") and layer.recurrent_states is not None:
            layer_states["recurrent_states"] = layer.recurrent_states.detach().clone().cpu()
        if layer_states:
            states[layer_idx] = layer_states
    return states


def format_for_model(tokenizer, text: str) -> str:
    """Apply chat template if the tokenizer has one."""
    if getattr(tokenizer, "chat_template", None) is not None:
        messages = [{"role": "user", "content": text}]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return text


def run_forward(model, tokenizer, text: str, device: str, max_new_tokens: int):
    """Run forward on a text string, generate answer, return hidden_states, logits, cache, answer.
    
    Note: `text` is assumed to already be formatted (e.g. via build_rag_input).
    """
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)

    with torch.no_grad():
        out = model(
            input_ids=ids,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )

    hidden_states = [h.detach().cpu() for h in out.hidden_states]  # tuple of [B, L, D]
    logits = out.logits.detach().cpu()
    cache = out.past_key_values
    ssm_states = extract_ssm_states(cache)

    # Greedy generate from last logits
    answer = greedy_generate(model, tokenizer, logits, cache, device, max_new_tokens)

    return {
        "hidden_states": hidden_states,
        "logits": logits,
        "ssm_states": ssm_states,
        "answer": answer,
        "seq_len": ids.shape[1],
    }


def greedy_generate(model, tokenizer, initial_logits, cache, device, max_new_tokens):
    """Greedy decode starting from initial logits (last token of prefill).
    Stops at EOS token.
    """
    eos_id = tokenizer.eos_token_id
    next_token_id = initial_logits[:, -1, :].argmax(dim=-1).unsqueeze(-1)
    generated = [next_token_id.item()]
    if generated[-1] == eos_id:
        return tokenizer.decode(generated, skip_special_tokens=True).strip()
    current_ids = next_token_id.to(device)
    current_cache = cache

    for _ in range(max_new_tokens - 1):
        with torch.no_grad():
            out = model(
                input_ids=current_ids,
                past_key_values=current_cache,
                use_cache=True,
                return_dict=True,
            )
        current_cache = out.past_key_values
        next_token_id = out.logits[:, -1, :].argmax(dim=-1).unsqueeze(-1)
        tid = next_token_id.item()
        generated.append(tid)
        if tid == eos_id:
            break
        current_ids = next_token_id.to(device)

    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def compute_f1(pred: str, gold: str) -> float:
    """Word-level F1 score."""
    pred_tokens = set(pred.lower().split())
    gold_tokens = set(gold.lower().split())
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = pred_tokens & gold_tokens
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gold_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_f1_first_n(pred: str, gold: str, n: int = 5) -> float:
    """F1 on first n words of prediction only."""
    pred_first = " ".join(pred.split()[:n])
    return compute_f1(pred_first, gold)


def answer_in_output(pred: str, gold: str) -> float:
    """Return 1.0 if gold answer appears as substring in prediction, 0.0 otherwise."""
    return 1.0 if gold.lower().strip() in pred.lower().strip() else 0.0


def compute_deviation_metrics(full_result, compare_result, ssm_layers: list[int]):
    """Compute deviation metrics between full and compare configurations."""
    metrics = {}

    # 1. hidden_state_l2 per layer
    hidden_l2s = []
    for layer_idx, (h_full, h_comp) in enumerate(zip(full_result["hidden_states"], compare_result["hidden_states"])):
        min_len = min(h_full.shape[1], h_comp.shape[1])
        # Compare only the overlapping prefix positions
        diff = h_full[:, :min_len, :] - h_comp[:, :min_len, :]
        l2 = torch.norm(diff, p=2, dim=(0, 1, 2)).item()
        hidden_l2s.append(l2)
    metrics["hidden_state_l2_per_layer"] = hidden_l2s
    metrics["hidden_state_l2_avg"] = float(np.mean(hidden_l2s))
    metrics["hidden_state_l2_final_layer"] = hidden_l2s[-1] if hidden_l2s else 0.0

    # 2. ssm_state_l2: compare final SSM states
    ssm_l2s = []
    for layer_idx in ssm_layers:
        if layer_idx not in full_result["ssm_states"]:
            continue
        if layer_idx not in compare_result["ssm_states"]:
            continue

        full_rs = full_result["ssm_states"][layer_idx].get("recurrent_states")
        comp_rs = compare_result["ssm_states"][layer_idx].get("recurrent_states")
        if full_rs is not None and comp_rs is not None:
            l2 = torch.norm(full_rs - comp_rs, p=2).item()
            ssm_l2s.append(l2)

        full_cs = full_result["ssm_states"][layer_idx].get("conv_states")
        comp_cs = compare_result["ssm_states"][layer_idx].get("conv_states")
        if full_cs is not None and comp_cs is not None:
            l2 = torch.norm(full_cs - comp_cs, p=2).item()
            ssm_l2s.append(l2)

    metrics["ssm_state_l2"] = float(np.mean(ssm_l2s)) if ssm_l2s else 0.0

    # 3. logit_kl on overlapping prefix
    logits_full = full_result["logits"]
    logits_comp = compare_result["logits"]
    min_len = min(logits_full.shape[1], logits_comp.shape[1])
    p = F.log_softmax(logits_full[:, :min_len, :], dim=-1)
    q = F.softmax(logits_comp[:, :min_len, :], dim=-1)
    kl = F.kl_div(p, q, reduction="batchmean").item()
    metrics["logit_kl"] = kl

    return metrics


def get_ssm_layers(model) -> list[int]:
    """Return layer indices that are pure SSM (Mamba) layers."""
    ssm_layers = []
    for i, layer in enumerate(model.model.layers):
        layer_type = type(layer).__name__
        if "Mamba" in layer_type and "Hybrid" not in layer_type:
            ssm_layers.append(i)
    return ssm_layers


def process_sample(model, tokenizer, instance, device, max_new_tokens, ssm_layers, num_chunks: int):
    """Process one sample under multiple context configurations."""
    chunks = instance["chunks"]
    question = instance["question"]
    gold_answer = instance.get("answer", "")

    # Build text strings for different configurations using build_rag_input
    # (which applies chat template correctly)
    from dataset_utils import build_rag_input
    chunk_texts = chunks[:num_chunks]

    full_text = build_rag_input(chunk_texts, question, tokenizer=tokenizer)
    prefix_1_text = build_rag_input(chunk_texts[:1], question, tokenizer=tokenizer) if len(chunk_texts) >= 1 else build_rag_input([], question, tokenizer=tokenizer)
    prefix_2_text = build_rag_input(chunk_texts[:2], question, tokenizer=tokenizer) if len(chunk_texts) >= 2 else prefix_1_text
    no_context_text = build_rag_input([], question, tokenizer=tokenizer)

    configs = {
        "full": full_text,
        "prefix_1": prefix_1_text,
        "prefix_2": prefix_2_text,
        "no_context": no_context_text,
    }

    # Run each config
    results = {}
    for name, text in configs.items():
        results[name] = run_forward(model, tokenizer, text, device, max_new_tokens)

    # SSM state deviation analysis: compare independent chunk prefills vs partial full prefills
    ssm_deviations = {}
    for j, chunk_text in enumerate(chunk_texts):
        # Partial full: [C1, ..., Cj]
        partial_text = "\n\n".join(chunk_texts[:j + 1])
        partial_result = run_forward(model, tokenizer, partial_text, device, 0)  # no generation needed

        # Independent: [Cj]
        indep_result = run_forward(model, tokenizer, chunk_text, device, 0)

        # Compare SSM states
        per_layer_dev = {}
        for layer_idx in ssm_layers:
            if layer_idx not in partial_result["ssm_states"] or layer_idx not in indep_result["ssm_states"]:
                continue
            devs = []
            for state_name in ["recurrent_states", "conv_states"]:
                s1 = partial_result["ssm_states"][layer_idx].get(state_name)
                s2 = indep_result["ssm_states"][layer_idx].get(state_name)
                if s1 is not None and s2 is not None:
                    devs.append(torch.norm(s1 - s2, p=2).item())
            if devs:
                per_layer_dev[layer_idx] = float(np.mean(devs))
        ssm_deviations[f"chunk_{j}"] = per_layer_dev

    # Compute deviation metrics
    metrics = {}
    for compare_name in ["prefix_1", "prefix_2", "no_context"]:
        dev = compute_deviation_metrics(results["full"], results[compare_name], ssm_layers)
        dev["f1_full"] = compute_f1(results["full"]["answer"], gold_answer)
        dev["f1_compare"] = compute_f1(results[compare_name]["answer"], gold_answer)
        dev["f1_drop"] = dev["f1_full"] - dev["f1_compare"]

        dev["f1_first5_full"] = compute_f1_first_n(results["full"]["answer"], gold_answer)
        dev["f1_first5_compare"] = compute_f1_first_n(results[compare_name]["answer"], gold_answer)
        dev["f1_first5_drop"] = dev["f1_first5_full"] - dev["f1_first5_compare"]

        dev["contain_full"] = answer_in_output(results["full"]["answer"], gold_answer)
        dev["contain_compare"] = answer_in_output(results[compare_name]["answer"], gold_answer)
        dev["contain_drop"] = dev["contain_full"] - dev["contain_compare"]

        metrics[compare_name] = dev

    return {
        "sample_meta": {
            "source": instance["source"],
            "total_tokens": instance["total_tokens"],
            "answer": gold_answer,
        },
        "answers": {k: results[k]["answer"] for k in results},
        "metrics": metrics,
        "ssm_independent_deviations": ssm_deviations,
    }


def compute_correlations_for_target(all_samples: list[dict], compare_name: str, target_key: str) -> dict[str, dict]:
    """Compute Spearman/Pearson correlation between each metric and target_key."""
    from scipy.stats import spearmanr, pearsonr

    metric_keys = [
        "hidden_state_l2_avg",
        "hidden_state_l2_final_layer",
        "ssm_state_l2",
        "logit_kl",
    ]

    correlations = {}
    for key in metric_keys:
        xs, ys = [], []
        for sample in all_samples:
            m = sample["metrics"][compare_name]
            if key in m and target_key in m:
                xs.append(m[key])
                ys.append(m[target_key])
        if len(xs) > 2:
            try:
                corr_s, p_s = spearmanr(xs, ys)
                corr_p, p_p = pearsonr(xs, ys)
                correlations[key] = {
                    "spearman": float(corr_s),
                    "spearman_p": float(p_s),
                    "pearson": float(corr_p),
                    "pearson_p": float(p_p),
                    "n": len(xs),
                }
            except Exception:
                correlations[key] = {"error": "computation failed"}
    return correlations


def compute_correlations(all_samples: list[dict], compare_name: str) -> dict[str, dict[str, dict]]:
    """Compute correlations against f1_drop, f1_first5_drop, and contain_drop."""
    return {
        "f1_drop": compute_correlations_for_target(all_samples, compare_name, "f1_drop"),
        "f1_first5_drop": compute_correlations_for_target(all_samples, compare_name, "f1_first5_drop"),
        "contain_drop": compute_correlations_for_target(all_samples, compare_name, "contain_drop"),
    }


def plot_correlations(all_samples, compare_name, output_dir: Path, model_name: str):
    """Scatter plots of each metric vs F1 drop."""
    metrics_info = [
        ("hidden_state_l2_avg", "Avg Hidden State L2"),
        ("hidden_state_l2_final_layer", "Final Layer Hidden State L2"),
        ("ssm_state_l2", "SSM State L2"),
        ("logit_kl", "Logit KL Divergence"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for ax, (key, label) in zip(axes, metrics_info):
        xs, ys = [], []
        for sample in all_samples:
            m = sample["metrics"][compare_name]
            if key in m and "f1_drop" in m:
                xs.append(m[key])
                ys.append(m["f1_drop"])

        if xs:
            ax.scatter(xs, ys, alpha=0.5)
            ax.set_xlabel(label)
            ax.set_ylabel("F1 Drop (full - compare)")
            ax.set_title(f"{label} vs F1 Drop")
            ax.grid(True, alpha=0.3)

            from scipy.stats import pearsonr
            if len(xs) > 2:
                try:
                    r, _ = pearsonr(xs, ys)
                    ax.text(
                        0.05, 0.95, f"r={r:.3f}",
                        transform=ax.transAxes, verticalalignment="top",
                        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5)
                    )
                except Exception:
                    pass

    safe_name = model_name.replace("/", "_")
    fig.suptitle(f"{model_name}: Metric Correlations ({compare_name})", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_dir / f"phase1_corr_{safe_name}_{compare_name}.png", dpi=150)
    plt.close(fig)


def plot_ssm_deviation_distribution(all_samples, output_dir: Path, model_name: str):
    """Plot distribution of SSM state deviations across chunks and layers."""
    # Collect all deviation values
    all_devs = []
    chunk_devs = {}
    for sample in all_samples:
        for chunk_key, layer_devs in sample["ssm_independent_deviations"].items():
            if chunk_key not in chunk_devs:
                chunk_devs[chunk_key] = []
            for layer_idx, dev in layer_devs.items():
                all_devs.append(dev)
                chunk_devs[chunk_key].append(dev)

    if not all_devs:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram of all deviations
    ax1.hist(all_devs, bins=50, alpha=0.7, edgecolor='black')
    ax1.set_xlabel("SSM State L2 Deviation")
    ax1.set_ylabel("Count")
    ax1.set_title(f"Distribution of SSM State Deviations\n(mean={np.mean(all_devs):.2f}, median={np.median(all_devs):.2f})")
    ax1.grid(True, alpha=0.3)

    # Per-chunk boxplot
    chunk_labels = sorted(chunk_devs.keys(), key=lambda x: int(x.split("_")[1]))
    chunk_data = [chunk_devs[k] for k in chunk_labels]
    ax2.boxplot(chunk_data, tick_labels=[k.replace("chunk_", "C") for k in chunk_labels])
    ax2.set_xlabel("Chunk")
    ax2.set_ylabel("SSM State L2 Deviation")
    ax2.set_title("SSM State Deviation per Chunk")
    ax2.grid(True, alpha=0.3)

    safe_name = model_name.replace("/", "_")
    fig.suptitle(f"{model_name}: SSM State Deviation Analysis", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_dir / f"phase1_ssm_dev_{safe_name}.png", dpi=150)
    plt.close(fig)


def aggregate_and_report(all_samples, model_name, output_dir: Path):
    """Save JSON + markdown report + plots."""
    compare_names = ["prefix_1", "prefix_2", "no_context"]

    summary = {"model_name": model_name, "num_samples": len(all_samples)}

    for name in compare_names:
        corr = compute_correlations(all_samples, name)

        def mean_metric(key):
            vals = [s["metrics"][name][key] for s in all_samples if key in s["metrics"][name]]
            return float(np.mean(vals)) if vals else 0.0

        summary[name] = {
            "mean_hidden_state_l2_avg": mean_metric("hidden_state_l2_avg"),
            "mean_ssm_state_l2": mean_metric("ssm_state_l2"),
            "mean_logit_kl": mean_metric("logit_kl"),
            "mean_f1_full": mean_metric("f1_full"),
            "mean_f1_compare": mean_metric("f1_compare"),
            "mean_f1_drop": mean_metric("f1_drop"),
            "mean_f1_first5_full": mean_metric("f1_first5_full"),
            "mean_f1_first5_compare": mean_metric("f1_first5_compare"),
            "mean_f1_first5_drop": mean_metric("f1_first5_drop"),
            "mean_contain_full": mean_metric("contain_full"),
            "mean_contain_compare": mean_metric("contain_compare"),
            "mean_contain_drop": mean_metric("contain_drop"),
            "correlations": corr,
        }

        plot_correlations(all_samples, name, output_dir, model_name)

    plot_ssm_deviation_distribution(all_samples, output_dir, model_name)

    # Save JSON
    safe_name = model_name.replace("/", "_")
    with open(output_dir / f"phase1_{safe_name}.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "samples": all_samples}, f, indent=2, ensure_ascii=False)

    # Markdown report
    report = f"""# Phase 1 Report: Metric Stack for {model_name}

## Summary

- **Samples**: {len(all_samples)}
- **Model**: {model_name}

## SSM Independent Deviation

Mean SSM state L2 deviation between "independent chunk prefill" and "partial full prefill":

"""
    all_devs = []
    for sample in all_samples:
        for chunk_key, layer_devs in sample["ssm_independent_deviations"].items():
            for dev in layer_devs.values():
                all_devs.append(dev)
    report += f"- Overall mean: {np.mean(all_devs):.4f}\n"
    report += f"- Overall median: {np.median(all_devs):.4f}\n\n"

    for name in compare_names:
        s = summary[name]
        report += f"""## {name.upper()} vs FULL

| Metric | Mean |
|--------|------|
| Hidden State L2 (avg) | {s['mean_hidden_state_l2_avg']:.4f} |
| SSM State L2 | {s['mean_ssm_state_l2']:.4f} |
| Logit KL | {s['mean_logit_kl']:.4f} |
| F1 (full) | {s['mean_f1_full']:.4f} |
| F1 ({name}) | {s['mean_f1_compare']:.4f} |
| F1 Drop | {s['mean_f1_drop']:.4f} |
| F1-first5 (full) | {s['mean_f1_first5_full']:.4f} |
| F1-first5 ({name}) | {s['mean_f1_first5_compare']:.4f} |
| F1-first5 Drop | {s['mean_f1_first5_drop']:.4f} |
| Contain (full) | {s['mean_contain_full']:.4f} |
| Contain ({name}) | {s['mean_contain_compare']:.4f} |
| Contain Drop | {s['mean_contain_drop']:.4f} |

### Correlations with F1 Drop

| Metric | Spearman r | Pearson r |
|--------|-----------|-----------|
"""
        for key, corr in s["correlations"]["f1_drop"].items():
            if "spearman" in corr:
                report += f"| {key} | {corr['spearman']:.3f} | {corr['pearson']:.3f} |\n"

        report += "\n### Correlations with F1-First5 Drop\n\n"
        report += "| Metric | Spearman r | Pearson r |\n|--------|-----------|-----------|\n"
        for key, corr in s["correlations"]["f1_first5_drop"].items():
            if "spearman" in corr:
                report += f"| {key} | {corr['spearman']:.3f} | {corr['pearson']:.3f} |\n"

        report += "\n### Correlations with Contain Drop\n\n"
        report += "| Metric | Spearman r | Pearson r |\n|--------|-----------|-----------|\n"
        for key, corr in s["correlations"]["contain_drop"].items():
            if "spearman" in corr:
                report += f"| {key} | {corr['spearman']:.3f} | {corr['pearson']:.3f} |\n"
        report += "\n"

    safe_name = model_name.replace("/", "_")
    report += f"""## Figures

- Correlation plots: `phase1_corr_{safe_name}_*.png`
- SSM deviation: `phase1_ssm_dev_{safe_name}.png`
"""

    safe_name = model_name.replace("/", "_")
    with open(output_dir / f"phase1_{safe_name}_report.md", "w", encoding="utf-8") as f:
        f.write(report)

    safe_name = model_name.replace("/", "_")
    print(f"[{model_name}] Report saved: {output_dir / f'phase1_{safe_name}_report.md'}")


def parse_args():
    parser = argparse.ArgumentParser(description="Phase 1: Metric Stack for Hybrid Cache Reuse")
    parser.add_argument("--model-id", type=str, default="Zyphra/Zamba2-1.2B-instruct")
    parser.add_argument("--model-name", type=str, default="Zamba2-1.2B")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--num-chunks", type=int, default=6)
    parser.add_argument("--max-tokens-per-chunk", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--output-dir", type=str, default="CacheBlendSSM/runs/phase1")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config(
        model_id=args.model_id,
        model_name=args.model_name,
        device=args.device,
        dtype=args.dtype,
        seed=args.seed,
        num_samples=args.num_samples,
        num_chunks=args.num_chunks,
        max_tokens_per_chunk=args.max_tokens_per_chunk,
        output_dir=args.output_dir,
        max_new_tokens=args.max_new_tokens,
    )

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    print(f"[{cfg.model_name}] Loading model...")
    model, tokenizer = load_model_and_tokenizer(cfg)

    print(f"[{cfg.model_name}] Building dataset (n={cfg.num_samples})...")
    instances = build_experiment_dataset(
        tokenizer,
        num_samples=cfg.num_samples,
        max_tokens_per_chunk=cfg.max_tokens_per_chunk,
        num_chunks=cfg.num_chunks,
        seed=cfg.seed,
        musique_ratio=0.5,
    )

    ssm_layers = get_ssm_layers(model)
    print(f"[{cfg.model_name}] SSM layers: {ssm_layers}")

    all_samples = []
    for idx, instance in enumerate(tqdm(instances, desc=f"Phase1-{cfg.model_name}")):
        try:
            result = process_sample(
                model, tokenizer, instance, cfg.device, cfg.max_new_tokens, ssm_layers, cfg.num_chunks
            )
            all_samples.append(result)
        except Exception as e:
            print(f"  Sample {idx} failed: {e}")
            import traceback
            traceback.print_exc()

    if not all_samples:
        print(f"[{cfg.model_name}] ERROR: No samples succeeded!")
        return

    aggregate_and_report(all_samples, cfg.model_name, out_dir)
    print(f"[{cfg.model_name}] Done. Processed {len(all_samples)} samples.")


if __name__ == "__main__":
    main()
