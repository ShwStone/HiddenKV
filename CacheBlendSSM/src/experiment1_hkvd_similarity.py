"""
Experiment 1: HKVD (High KV Deviation) token similarity across attention layers.

Compares Zamba2 (Hybrid, attention layers separated by SSM blocks) vs
Qwen2.5-3B (pure Transformer, adjacent attention layers).

For each sample:
  1. Full prefill on [chunks + question] -> KV_full
  2. Per-chunk prefill + RoPE shift + concat -> KV_reuse (chunks only)
  3. Compute per-token deviation d_l(j) for each attention layer
  4. Select top-r% HKVD tokens S_l(r) on each layer
  5. Measure similarity between S_l and S_{l'} for adjacent attention layer pairs

Metrics: Jaccard, Spearman rank correlation, Hit@k
"""

import argparse
import json
import math
import os
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# Ensure sibling modules are importable when run as script or module
_SCRIPT_DIR = Path(__file__).parent.resolve()
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from dataset_utils import build_experiment_dataset
from model_cache_utils import (
    get_attention_kv,
    get_attention_layer_indices,
    get_rope_theta,
    get_num_attention_layers,
)
from rope_utils import apply_rope_shift, compute_token_wise_kv_deviation


@dataclass
class Exp1Config:
    model_id: str
    model_name: str  # "zamba2" or "qwen"
    device: str
    dtype: str
    seed: int
    num_samples: int
    num_chunks: int
    max_tokens_per_chunk: int
    musique_ratio: float
    output_dir: str


def parse_dtype(name: str) -> torch.dtype:
    table = {
        "float16": torch.float16, "fp16": torch.float16,
        "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
        "float32": torch.float32, "fp32": torch.float32,
    }
    return table.get(name.lower(), torch.bfloat16)


def load_model_and_tokenizer(cfg: Exp1Config):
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


def tokenize_chunks(tokenizer, chunks: list[str], device: str) -> list[torch.Tensor]:
    """Tokenize each chunk independently with add_special_tokens=False."""
    return [
        tokenizer(chunk, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        for chunk in chunks
    ]


def tokenize_full(tokenizer, prompt: str, device: str) -> torch.Tensor:
    """Tokenize full prompt."""
    return tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)


def run_full_prefill(model, full_ids: torch.Tensor) -> Any:
    """Run full prefill and return past_key_values."""
    with torch.no_grad():
        out = model(input_ids=full_ids, use_cache=True, return_dict=True)
    return out.past_key_values


def run_chunk_prefill(model, chunk_ids: torch.Tensor) -> Any:
    """Run prefill on a single chunk and return past_key_values."""
    with torch.no_grad():
        out = model(input_ids=chunk_ids, use_cache=True, return_dict=True)
    return out.past_key_values


def build_reuse_kv_for_chunks(
    model,
    tokenizer,
    chunks: list[str],
    device: str,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], list[int]]:
    """Build reused KV cache by prefill-ing each chunk independently and shifting RoPE.

    Returns:
        reuse_keys: {layer_idx: [batch, kv_heads, total_chunk_tokens, head_dim]}
        reuse_values: {layer_idx: same}
        chunk_offsets: list of start positions for each chunk in the concatenated sequence
    """
    chunk_ids_list = tokenize_chunks(tokenizer, chunks, device)
    chunk_caches = [run_chunk_prefill(model, cid) for cid in chunk_ids_list]

    # Determine which layers have attention
    attn_layers = get_attention_layer_indices(model)
    rope_theta = get_rope_theta(model)

    reuse_keys: dict[int, torch.Tensor] = {}
    reuse_values: dict[int, torch.Tensor] = {}
    chunk_offsets: list[int] = []
    offset = 0

    for layer_idx in attn_layers:
        k_list: list[torch.Tensor] = []
        v_list: list[torch.Tensor] = []
        offset = 0
        chunk_offsets_local: list[int] = []

        for chunk_ids, chunk_cache in zip(chunk_ids_list, chunk_caches):
            k, v = get_attention_kv(chunk_cache, layer_idx)
            # RoPE shift: chunk was prefilled at positions 0..len-1, but in full input starts at offset
            k_shifted = apply_rope_shift(k, shift=offset, theta=rope_theta)
            k_list.append(k_shifted)
            v_list.append(v)
            chunk_offsets_local.append(offset)
            offset += chunk_ids.shape[1]

        reuse_keys[layer_idx] = torch.cat(k_list, dim=2)
        reuse_values[layer_idx] = torch.cat(v_list, dim=2)
        if layer_idx == attn_layers[0]:
            chunk_offsets = chunk_offsets_local

    return reuse_keys, reuse_values, chunk_offsets


def extract_chunk_kv_from_full(
    full_cache: Any,
    attn_layers: list[int],
    chunk_offsets: list[int],
    chunk_lengths: list[int],
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Extract KV for chunk tokens only from full prefill cache.

    Returns:
        full_keys: {layer_idx: [batch, kv_heads, total_chunk_tokens, head_dim]}
        full_values: {layer_idx: same}
    """
    full_keys: dict[int, torch.Tensor] = {}
    full_values: dict[int, torch.Tensor] = {}

    for layer_idx in attn_layers:
        k_full, v_full = get_attention_kv(full_cache, layer_idx)
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        for start, length in zip(chunk_offsets, chunk_lengths):
            k_parts.append(k_full[:, :, start : start + length, :])
            v_parts.append(v_full[:, :, start : start + length, :])
        full_keys[layer_idx] = torch.cat(k_parts, dim=2)
        full_values[layer_idx] = torch.cat(v_parts, dim=2)

    return full_keys, full_values


def compute_layer_deviations(
    reuse_keys: dict[int, torch.Tensor],
    reuse_values: dict[int, torch.Tensor],
    full_keys: dict[int, torch.Tensor],
    full_values: dict[int, torch.Tensor],
    attn_layers: list[int],
) -> dict[int, torch.Tensor]:
    """Compute per-token deviation d_l(j) for each attention layer.

    Returns:
        {layer_idx: [seq_len] tensor of deviations}
    """
    deviations: dict[int, torch.Tensor] = {}
    for layer_idx in attn_layers:
        d = compute_token_wise_kv_deviation(
            reuse_keys[layer_idx], reuse_values[layer_idx],
            full_keys[layer_idx], full_values[layer_idx],
        )
        deviations[layer_idx] = d
    return deviations


def select_hkvd_tokens(deviations: torch.Tensor, ratio: float) -> set[int]:
    """Select top-r% tokens with highest deviation.

    Args:
        deviations: [seq_len] tensor
        ratio: fraction in (0, 1]

    Returns:
        Set of token indices.
    """
    seq_len = deviations.shape[0]
    k = max(1, int(math.ceil(seq_len * ratio)))
    topk_indices = torch.topk(deviations, k=k).indices.tolist()
    return set(topk_indices)


def select_topp_tokens(deviations: torch.Tensor, p: float) -> set[int]:
    """Select minimum set of tokens whose cumulative deviation >= p% of total.

    Args:
        deviations: [seq_len] tensor
        p: percentage in [0, 100]

    Returns:
        Set of token indices.
    """
    total = float(deviations.sum().item())
    if total <= 0 or p >= 100:
        return set(range(deviations.shape[0]))
    sorted_vals, sorted_idx = torch.sort(deviations, descending=True)
    cumsum = torch.cumsum(sorted_vals, dim=0)
    threshold = p / 100.0 * total
    k = int(torch.searchsorted(cumsum, threshold).item()) + 1
    k = min(k, deviations.shape[0])
    return set(sorted_idx[:k].tolist())


def compute_jaccard(set_a: set[int], set_b: set[int]) -> float:
    if not set_a and not set_b:
        return 1.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / union if union > 0 else 0.0


def compute_f1(set_a: set[int], set_b: set[int]) -> float:
    """F1 score between two token sets."""
    if not set_a and not set_b:
        return 1.0
    tp = len(set_a & set_b)
    fp = len(set_a - set_b)
    fn = len(set_b - set_a)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_deviation_coverage(deviations: torch.Tensor, selected_set: set[int]) -> float:
    """Fraction of total deviation covered by selected tokens.

    Args:
        deviations: [seq_len] tensor
        selected_set: set of token indices

    Returns:
        Fraction in [0, 1]
    """
    total = float(deviations.sum().item())
    if total <= 0:
        return 0.0
    if not selected_set:
        return 0.0
    selected_sum = float(deviations[list(selected_set)].sum().item())
    return selected_sum / total


def compute_hit_at_k(rank_a: np.ndarray, rank_b: np.ndarray, k: int) -> float:
    """Hit@k: fraction of top-k tokens in layer_a that are also in top-k of layer_b.

    Args:
        rank_a, rank_b: argsort arrays (ascending order of deviation -> rank 0 is highest deviation)
        k: top-k size
    """
    topk_a = set(rank_a[:k].tolist())
    topk_b = set(rank_b[:k].tolist())
    if not topk_a:
        return 0.0
    return len(topk_a & topk_b) / len(topk_a)


def compute_spearman_rank(dev_a: torch.Tensor, dev_b: torch.Tensor) -> float:
    """Spearman rank correlation between deviation vectors."""
    a = dev_a.detach().cpu().float().numpy()
    b = dev_b.detach().cpu().float().numpy()
    if len(a) < 2:
        return 0.0
    corr, _ = spearmanr(a, b)
    return float(corr) if not math.isnan(corr) else 0.0


def compute_pairwise_metrics(
    deviations: dict[int, torch.Tensor],
    layer_a: int,
    layer_b: int,
    ratios: list[float],
    k_values: list[int],
    topp_values: list[float],
) -> dict[str, Any]:
    """Compute all metrics for a pair of attention layers."""
    dev_a = deviations[layer_a]
    dev_b = deviations[layer_b]
    seq_len = dev_a.shape[0]

    # Ranks (argsort ascending -> index 0 is highest deviation)
    rank_a = np.argsort(dev_a.detach().cpu().float().numpy())
    rank_b = np.argsort(dev_b.detach().cpu().float().numpy())

    results: dict[str, Any] = {
        "layer_a": layer_a,
        "layer_b": layer_b,
        "seq_len": seq_len,
        "jaccard": {},
        "f1": {},
        "deviation_coverage": {},
        "spearman": compute_spearman_rank(dev_a, dev_b),
        "hit_at_k": {},
        "topp_overlap": {},
        "topp_coverage": {},
    }

    for r in ratios:
        set_a = select_hkvd_tokens(dev_a, r)
        set_b = select_hkvd_tokens(dev_b, r)
        results["jaccard"][f"r{int(r*100)}"] = compute_jaccard(set_a, set_b)
        results["f1"][f"r{int(r*100)}"] = compute_f1(set_a, set_b)
        # Coverage: if we use layer_a's HKVD tokens on layer_b, how much deviation is covered?
        results["deviation_coverage"][f"r{int(r*100)}"] = compute_deviation_coverage(dev_b, set_a)

    for k in k_values:
        results["hit_at_k"][f"k{k}"] = compute_hit_at_k(rank_a, rank_b, k)

    for p in topp_values:
        set_a = select_topp_tokens(dev_a, p)
        set_b = select_topp_tokens(dev_b, p)
        results["topp_overlap"][f"p{int(p)}"] = compute_jaccard(set_a, set_b)
        results["topp_coverage"][f"p{int(p)}"] = compute_deviation_coverage(dev_b, set_a)

    return results


def process_single_sample(
    model,
    tokenizer,
    instance: dict[str, Any],
    device: str,
    ratios: list[float],
    k_values: list[int],
    topp_values: list[float],
) -> dict[str, Any]:
    """Process one RAG instance and return per-pair metrics.

    Returns dict with:
        - sample_meta: source, question, total_tokens, etc.
        - pair_results: list of metric dicts for each attention layer pair
        - deviations: {layer_idx: [seq_len]} (for debugging)
    """
    chunks = instance["chunks"]
    chunk_ids_list = [cid.to(device) for cid in instance["chunk_token_ids"]]
    full_ids = instance["full_token_ids"].to(device)
    chunk_offsets = instance["chunk_offsets"]
    chunk_lengths = instance["chunk_token_counts"]

    # 1. Full prefill
    full_cache = run_full_prefill(model, full_ids)

    # 2. Full reuse (per-chunk prefill + RoPE shift)
    reuse_keys, reuse_values, _ = build_reuse_kv_for_chunks(model, tokenizer, chunks, device)

    # 3. Extract chunk KV from full cache
    attn_layers = get_attention_layer_indices(model)
    full_keys, full_values = extract_chunk_kv_from_full(
        full_cache, attn_layers, chunk_offsets, chunk_lengths
    )

    # 4. Compute deviations
    deviations = compute_layer_deviations(
        reuse_keys, reuse_values, full_keys, full_values, attn_layers
    )

    # 5. Compute pairwise metrics
    pair_results: list[dict[str, Any]] = []
    for i in range(len(attn_layers) - 1):
        layer_a = attn_layers[i]
        layer_b = attn_layers[i + 1]
        metrics = compute_pairwise_metrics(
            deviations, layer_a, layer_b, ratios, k_values, topp_values
        )
        pair_results.append(metrics)

    return {
        "sample_meta": {
            "source": instance["source"],
            "dataset_idx": instance["dataset_idx"],
            "total_tokens": instance["total_tokens"],
            "num_chunks": len(chunks),
            "chunk_token_counts": instance["chunk_token_counts"],
        },
        "pair_results": pair_results,
        "deviation_summary": {
            str(layer_idx): {
                "mean": float(dev.mean().item()),
                "max": float(dev.max().item()),
                "min": float(dev.min().item()),
                "std": float(dev.std().item()),
            }
            for layer_idx, dev in deviations.items()
        },
    }


def aggregate_results(all_samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-sample pair_results into model-level statistics."""
    # Collect all pair metrics
    all_pairs: list[dict[str, Any]] = []
    for sample in all_samples:
        all_pairs.extend(sample["pair_results"])

    if not all_pairs:
        return {}

    # Group by layer pair
    pair_groups: dict[str, list[dict[str, Any]]] = {}
    for p in all_pairs:
        key = f"{p['layer_a']}_{p['layer_b']}"
        pair_groups.setdefault(key, []).append(p)

    def _agg_scalar(vals: list[float]) -> dict[str, float]:
        return {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "p25": float(np.percentile(vals, 25)),
            "p50": float(np.percentile(vals, 50)),
            "p75": float(np.percentile(vals, 75)),
        }

    summary: dict[str, Any] = {}
    for key, group in pair_groups.items():
        n = len(group)
        jaccard_keys = [k for k in group[0]["jaccard"].keys()]
        hit_keys = [k for k in group[0]["hit_at_k"].keys()]
        f1_keys = [k for k in group[0]["f1"].keys()]
        devcov_keys = [k for k in group[0]["deviation_coverage"].keys()]
        topp_keys = [k for k in group[0]["topp_overlap"].keys()]
        toppcov_keys = [k for k in group[0]["topp_coverage"].keys()]

        summary[key] = {
            "count": n,
            "layer_a": group[0]["layer_a"],
            "layer_b": group[0]["layer_b"],
            "jaccard": {k: _agg_scalar([g["jaccard"][k] for g in group]) for k in jaccard_keys},
            "f1": {k: _agg_scalar([g["f1"][k] for g in group]) for k in f1_keys},
            "deviation_coverage": {k: _agg_scalar([g["deviation_coverage"][k] for g in group]) for k in devcov_keys},
            "spearman": _agg_scalar([g["spearman"] for g in group]),
            "hit_at_k": {k: _agg_scalar([g["hit_at_k"][k] for g in group]) for k in hit_keys},
            "topp_overlap": {k: _agg_scalar([g["topp_overlap"][k] for g in group]) for k in topp_keys},
            "topp_coverage": {k: _agg_scalar([g["topp_coverage"][k] for g in group]) for k in toppcov_keys},
        }

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 1: HKVD layer similarity")
    parser.add_argument("--model-id", type=str, required=True)
    parser.add_argument("--model-name", type=str, required=True, choices=["zamba2", "qwen"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--num-chunks", type=int, default=6)
    parser.add_argument("--max-tokens-per-chunk", type=int, default=128)
    parser.add_argument("--musique-ratio", type=float, default=0.5)
    parser.add_argument("--ratios", type=str, default="0.05,0.10,0.15,0.20")
    parser.add_argument("--k-values", type=str, default="5,10,20,50")
    parser.add_argument("--topp-values", type=str, default="80,90,95")
    parser.add_argument("--output-dir", type=str, default="CacheBlendSSM/runs/exp1_hkvd")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Exp1Config(
        model_id=args.model_id,
        model_name=args.model_name,
        device=args.device,
        dtype=args.dtype,
        seed=args.seed,
        num_samples=args.num_samples,
        num_chunks=args.num_chunks,
        max_tokens_per_chunk=args.max_tokens_per_chunk,
        musique_ratio=args.musique_ratio,
        output_dir=args.output_dir,
    )

    ratios = [float(x) for x in args.ratios.split(",")]
    k_values = [int(x) for x in args.k_values.split(",")]
    topp_values = [float(x) for x in args.topp_values.split(",")]

    out_dir = Path(cfg.output_dir) / cfg.model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    print(f"[{cfg.model_name}] Loading model: {cfg.model_id}")
    model, tokenizer = load_model_and_tokenizer(cfg)

    print(f"[{cfg.model_name}] Building dataset (n={cfg.num_samples}, chunks={cfg.num_chunks})...")
    # Load datasets to report total sizes
    from dataset_utils import load_2wikimqa_df, load_musique_df
    df_2wiki = load_2wikimqa_df("train")
    df_musique = load_musique_df("train")
    print(f"[{cfg.model_name}]   2WikiMultihopQA total: {len(df_2wiki)} samples")
    print(f"[{cfg.model_name}]   Musique total: {len(df_musique)} samples")

    instances = build_experiment_dataset(
        tokenizer,
        num_samples=cfg.num_samples,
        max_tokens_per_chunk=cfg.max_tokens_per_chunk,
        num_chunks=cfg.num_chunks,
        seed=cfg.seed,
        musique_ratio=cfg.musique_ratio,
    )
    print(f"[{cfg.model_name}] Built {len(instances)} instances")

    # Print random sample details for sanity check
    rng = random.Random(cfg.seed)
    sample_indices = rng.sample(range(len(instances)), min(3, len(instances)))
    print(f"[{cfg.model_name}] Random sample details:")
    for i, idx in enumerate(sample_indices):
        inst = instances[idx]
        print(f"  Sample[{idx}] source={inst['source']} total_tokens={inst['total_tokens']} "
              f"chunk_counts={inst['chunk_token_counts']} question={inst['question'][:80]}...")

    # Dataset sanity check
    for i, inst in enumerate(instances[:3]):
        print(f"\n[{cfg.model_name}] === Sample {i} ({inst['source']}, idx={inst['dataset_idx']}) ===")
        print(f"  Question: {inst['question'][:80]}...")
        print(f"  Answer: {inst['answer'][:40]}...")
        print(f"  Total tokens: {inst['total_tokens']}")
        print(f"  Chunks ({len(inst['chunks'])}):")
        for j, (c, cnt) in enumerate(zip(inst['chunks'], inst['chunk_token_counts'])):
            print(f"    [{j}] ({cnt} tok): {c[:60]}...")
        print(f"  Prompt tail: ...{inst['prompt'][-100:]}")
        print(f"  Chunk offsets: {inst['chunk_offsets']}")
        print(f"  Full token count: {inst['full_token_ids'].shape[1]}")
        # Verify alignment
        sum_chunks = sum(inst['chunk_token_counts']) + (len(inst['chunks'])-1) * len(tokenizer.encode("\n\n", add_special_tokens=False))
        prompt_toks = len(tokenizer.encode(inst['prompt'], add_special_tokens=False))
        print(f"  Alignment check: chunk_sum+seps={sum_chunks}, prompt_encode={prompt_toks}, full_ids={inst['full_token_ids'].shape[1]}")
        match = sum_chunks == inst['full_token_ids'].shape[1] == prompt_toks
        print(f"  Alignment OK: {match}")

    attn_layers = get_attention_layer_indices(model)
    print(f"\n[{cfg.model_name}] Attention layers: {attn_layers}")

    all_samples: list[dict[str, Any]] = []
    for idx, instance in enumerate(tqdm(instances, desc=f"Exp1-{cfg.model_name}")):
        try:
            result = process_single_sample(
                model, tokenizer, instance, cfg.device, ratios, k_values, topp_values
            )
            all_samples.append(result)
        except Exception as e:
            print(f"  Sample {idx} failed: {e}")
            import traceback
            traceback.print_exc()

    summary = aggregate_results(all_samples)

    output = {
        "config": asdict(cfg),
        "ratios": ratios,
        "k_values": k_values,
        "topp_values": topp_values,
        "attention_layers": attn_layers,
        "num_samples_processed": len(all_samples),
        "per_sample_results": all_samples,
        "summary": summary,
    }

    out_path = out_dir / "exp1_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"[{cfg.model_name}] Results saved to: {out_path}")
    print(f"[{cfg.model_name}] Done. Processed {len(all_samples)} samples.")


if __name__ == "__main__":
    main()
