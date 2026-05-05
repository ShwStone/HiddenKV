"""
Reproduce CacheBlend Figure 6: Attention deviation vs recompute ratio.

For each attention layer:
  1. Compute KV deviation d_l(j) for each token
  2. Sort tokens by d_l(j) descending
  3. For recompute ratio r in [0%, 5%, ..., 100%]:
     - Keep full KV for top-r% highest-deviation tokens
     - Keep reuse KV for remaining tokens
     - Compute attention output with mixed KV + full Q
     - Measure attention output deviation from full
  4. Plot curve per layer

Key assumption (Insight 1):
  Recomputing tokens with higher KV deviation reduces attention deviation more.
"""

import argparse
import json
import math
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
from model_cache_utils import get_attention_kv, get_attention_layer_indices, get_rope_theta
from rope_utils import apply_rope_shift


@dataclass
class Fig6Config:
    model_id: str
    model_name: str
    device: str
    dtype: str
    seed: int
    num_samples: int
    num_chunks: int
    max_tokens_per_chunk: int
    output_dir: str


def parse_dtype(name: str) -> torch.dtype:
    table = {
        "float16": torch.float16, "fp16": torch.float16,
        "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
        "float32": torch.float32, "fp32": torch.float32,
    }
    return table.get(name.lower(), torch.bfloat16)


def load_model_and_tokenizer(cfg: Fig6Config):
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


def run_chunk_prefill(model, chunk_ids: torch.Tensor):
    with torch.no_grad():
        out = model(input_ids=chunk_ids, use_cache=True, return_dict=True)
    return out.past_key_values


def build_reuse_kv_for_chunks(model, tokenizer, chunks, device):
    chunk_ids_list = [
        tokenizer(chunk, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        for chunk in chunks
    ]
    chunk_caches = [run_chunk_prefill(model, cid) for cid in chunk_ids_list]

    attn_layers = get_attention_layer_indices(model)
    rope_theta = get_rope_theta(model)

    reuse_keys, reuse_values = {}, {}
    for layer_idx in attn_layers:
        k_list, v_list = [], []
        offset = 0
        for chunk_ids, chunk_cache in zip(chunk_ids_list, chunk_caches):
            k, v = get_attention_kv(chunk_cache, layer_idx)
            k_shifted = apply_rope_shift(k, shift=offset, theta=rope_theta)
            k_list.append(k_shifted)
            v_list.append(v)
            offset += chunk_ids.shape[1]
        reuse_keys[layer_idx] = torch.cat(k_list, dim=2)
        reuse_values[layer_idx] = torch.cat(v_list, dim=2)

    return reuse_keys, reuse_values


def extract_chunk_kv_from_full(full_cache, attn_layers, chunk_offsets, chunk_lengths):
    full_keys, full_values = {}, {}
    for layer_idx in attn_layers:
        k_full, v_full = get_attention_kv(full_cache, layer_idx)
        k_parts, v_parts = [], []
        for start, length in zip(chunk_offsets, chunk_lengths):
            k_parts.append(k_full[:, :, start : start + length, :])
            v_parts.append(v_full[:, :, start : start + length, :])
        full_keys[layer_idx] = torch.cat(k_parts, dim=2)
        full_values[layer_idx] = torch.cat(v_parts, dim=2)
    return full_keys, full_values


def compute_token_wise_kv_deviation(k_reuse, v_reuse, k_full, v_full):
    d_k = torch.norm(k_reuse - k_full, p=2, dim=(0, 1, 3))
    d_v = torch.norm(v_reuse - v_full, p=2, dim=(0, 1, 3))
    return (d_k + d_v) / 2.0


def compute_attention_weights(q, k, scale=None):
    """Compute softmax attention weights matrix."""
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    return F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)


def get_attn_module(model, layer_idx):
    """Get the attention module for a given layer index."""
    layer = model.model.layers[layer_idx]
    attn = getattr(layer, "self_attn", None)
    if attn is None:
        attn = getattr(getattr(layer, "shared_transformer", None), "self_attn", None)
    return attn


def extract_q_and_cos_sin(model, full_ids, attn_layers):
    """Extract per-layer Q (after RoPE) via hooks on q_proj and self_attn kwargs.

    We hook:
      - q_proj output -> raw Q before reshape
      - self_attn kwargs -> position_embeddings (cos, sin)
    Then we manually reshape Q and apply RoPE.
    """
    q_raw_cache: dict[int, torch.Tensor] = {}
    cos_sin_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    hooks = []

    def make_proj_hook(cache_dict, layer_idx):
        def hook(module, input, output):
            cache_dict[layer_idx] = output.detach().clone()
        return hook

    def make_attn_hook(layer_idx):
        def hook(module, args, kwargs, output):
            pe = kwargs.get("position_embeddings", None)
            if pe is not None:
                cos_sin_cache[layer_idx] = pe
        return hook

    for layer_idx in attn_layers:
        attn = get_attn_module(model, layer_idx)
        if attn is None:
            continue

        h_q = attn.q_proj.register_forward_hook(make_proj_hook(q_raw_cache, layer_idx))
        h_attn = attn.register_forward_hook(make_attn_hook(layer_idx), with_kwargs=True)
        hooks.extend([h_q, h_attn])

    try:
        with torch.no_grad():
            _ = model(input_ids=full_ids, use_cache=True, return_dict=True)
    finally:
        for h in hooks:
            h.remove()

    q_cache: dict[int, torch.Tensor] = {}
    for layer_idx in attn_layers:
        if layer_idx not in q_raw_cache or layer_idx not in cos_sin_cache:
            continue

        attn = get_attn_module(model, layer_idx)
        if attn is None:
            continue

        num_heads = getattr(attn.config, "num_attention_heads", 1)
        head_dim = getattr(attn, "head_dim", q_raw_cache[layer_idx].shape[-1] // num_heads)

        q_raw = q_raw_cache[layer_idx]
        batch, seq_len = q_raw.shape[0], q_raw.shape[1]
        q = q_raw.view(batch, seq_len, num_heads, head_dim).transpose(1, 2)

        cos, sin = cos_sin_cache[layer_idx]

        # Apply RoPE
        if "qwen2" in str(type(attn)).lower():
            from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb as _apply_rotary
        elif "zamba2" in str(type(attn)).lower():
            from transformers.models.zamba2.modeling_zamba2 import apply_rotary_pos_emb as _apply_rotary
        else:
            _apply_rotary = None

        if _apply_rotary is not None:
            q_rot, _ = _apply_rotary(q, q, cos, sin, unsqueeze_dim=1)
            q_cache[layer_idx] = q_rot
        else:
            q_cache[layer_idx] = q

    # Run full prefill to get cache
    with torch.no_grad():
        out = model(input_ids=full_ids, use_cache=True, return_dict=True)
    full_cache = out.past_key_values

    return q_cache, full_cache


def build_forward_attention_mask(
    full_seq: int,
    chunk_seq: int,
    chunk_offsets: list[int],
    chunk_lengths: list[int],
    device: str,
) -> torch.Tensor:
    """Build boolean mask for forward (cross-chunk) attention positions.

    Forward attention = query in chunk c (c>=1) attends to key in any chunk < c;
                      + query in question/answer_prompt attends to any chunk key.

    Q shape: [batch, heads, full_seq, head_dim] (includes question, answer_prompt)
    K shape: [batch, heads, chunk_seq, head_dim] (only chunks, no question)

    Mask shape: [full_seq, chunk_seq]
    """
    mask = torch.zeros(full_seq, chunk_seq, dtype=torch.bool, device=device)

    # Map Q position -> chunk index (-1 for non-chunk: question, answer_prompt, separators)
    q_to_chunk = torch.full((full_seq,), -1, dtype=torch.long, device=device)
    for c in range(len(chunk_offsets)):
        start = chunk_offsets[c]
        end = start + chunk_lengths[c]
        q_to_chunk[start:end] = c

    # Map K position -> chunk index
    k_to_chunk = torch.full((chunk_seq,), -1, dtype=torch.long, device=device)
    pos = 0
    for c in range(len(chunk_lengths)):
        k_to_chunk[pos : pos + chunk_lengths[c]] = c
        pos += chunk_lengths[c]

    # For queries in chunk c (c >= 1), forward keys are in chunks 0..c-1
    for c in range(1, len(chunk_offsets)):
        q_pos = (q_to_chunk == c)
        k_end = sum(chunk_lengths[:c])
        mask[q_pos, :k_end] = True

    # For queries not in any chunk (question, answer_prompt, separators),
    # they attend to all chunk keys as "suffix"
    q_nonchunk = (q_to_chunk == -1)
    mask[q_nonchunk, :] = True

    return mask


def compute_figure6_curves(
    q_cache: dict[int, torch.Tensor],
    full_keys: dict[int, torch.Tensor],
    full_values: dict[int, torch.Tensor],
    reuse_keys: dict[int, torch.Tensor],
    reuse_values: dict[int, torch.Tensor],
    attn_layers: list[int],
    ratios: list[float],
    model,
    chunk_offsets: list[int],
    chunk_lengths: list[int],
) -> dict[int, list[float]]:
    layer_curves: dict[int, list[float]] = {}

    for layer_idx in attn_layers:
        if layer_idx not in q_cache:
            continue

        q = q_cache[layer_idx]
        k_full = full_keys[layer_idx]
        v_full = full_values[layer_idx]
        k_reuse = reuse_keys[layer_idx]
        v_reuse = reuse_values[layer_idx]

        # Handle GQA: repeat K to match Q's num_heads
        if k_full.shape[1] != q.shape[1]:
            repeat = q.shape[1] // k_full.shape[1]
            k_full = k_full.repeat_interleave(repeat, dim=1)
            k_reuse = k_reuse.repeat_interleave(repeat, dim=1)

        # Get scaling from model
        attn = get_attn_module(model, layer_idx)
        scale = getattr(attn, "scaling", None)

        # Compute per-token KV deviation (only for chunk tokens)
        deviations = compute_token_wise_kv_deviation(k_reuse, v_reuse, k_full, v_full)
        chunk_seq = deviations.shape[0]
        sorted_indices = torch.argsort(deviations, descending=True).cpu().numpy()

        # Build forward attention mask
        device = q.device
        full_seq = q.shape[2]
        forward_mask = build_forward_attention_mask(
            full_seq, chunk_seq, chunk_offsets, chunk_lengths, device
        )

        # Reference: full attention weight matrix (Q includes question, K only chunks)
        weights_full = compute_attention_weights(q, k_full, scale)

        curve = []
        for r in ratios:
            if r >= 1.0:
                weights_partial = weights_full
            elif r <= 0.0:
                weights_partial = compute_attention_weights(q, k_reuse, scale)
            else:
                k = max(1, int(math.ceil(chunk_seq * r)))
                recompute_set = set(sorted_indices[:k].tolist())

                k_partial = k_reuse.clone()
                for idx in recompute_set:
                    k_partial[:, :, idx, :] = k_full[:, :, idx, :]

                weights_partial = compute_attention_weights(q, k_partial, scale)

            # Only compute L1 deviation over forward (cross-chunk) attention positions
            diff = torch.abs(weights_partial - weights_full)
            # forward_mask: [full_seq, chunk_seq] -> [1, 1, full_seq, chunk_seq]
            dev = (diff * forward_mask.unsqueeze(0).unsqueeze(0)).sum().item()
            curve.append(dev)

        layer_curves[layer_idx] = curve

    return layer_curves


def process_sample(
    model,
    tokenizer,
    instance: dict[str, Any],
    device: str,
    ratios: list[float],
    attn_layers: list[int],
) -> dict[str, Any]:
    chunks = instance["chunks"]
    full_ids = instance["full_token_ids"].to(device)
    chunk_offsets = instance["chunk_offsets"]
    chunk_lengths = instance["chunk_token_counts"]

    # 1. Extract Q (after RoPE) and full cache
    q_cache, full_cache = extract_q_and_cos_sin(model, full_ids, attn_layers)

    # 2. Build reuse KV
    reuse_keys, reuse_values = build_reuse_kv_for_chunks(model, tokenizer, chunks, device)

    # 3. Extract chunk KV from full cache
    full_keys, full_values = extract_chunk_kv_from_full(
        full_cache, attn_layers, chunk_offsets, chunk_lengths
    )

    # 4. Compute Figure 6 curves
    layer_curves = compute_figure6_curves(
        q_cache, full_keys, full_values, reuse_keys, reuse_values,
        attn_layers, ratios, model, chunk_offsets, chunk_lengths,
    )

    return {
        "sample_meta": {
            "source": instance["source"],
            "total_tokens": instance["total_tokens"],
        },
        "layer_curves": layer_curves,
    }


def aggregate_and_plot(
    all_samples: list[dict[str, Any]],
    attn_layers: list[int],
    ratios: list[float],
    model_name: str,
    output_dir: Path,
):
    layer_data = {l: [] for l in attn_layers}
    for sample in all_samples:
        for layer_idx, curve in sample["layer_curves"].items():
            layer_data[layer_idx].append(curve)

    layer_mean = {}
    for layer_idx in attn_layers:
        curves = np.array(layer_data[layer_idx])
        layer_mean[layer_idx] = curves.mean(axis=0).tolist()

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0, 1, len(attn_layers)))

    for i, layer_idx in enumerate(attn_layers):
        mean_curve = layer_mean[layer_idx]
        ax.plot(
            [r * 100 for r in ratios],
            mean_curve,
            marker="o",
            label=f"Layer {layer_idx}",
            color=colors[i],
            linewidth=2,
        )

    ax.set_title(f"{model_name}: Attention Deviation vs Recompute Ratio")
    ax.set_xlabel("Recompute Ratio (%)")
    ax.set_ylabel("Forward Attention Deviation (L1)")
    ax.legend(title="Attention Layer", loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    fig.tight_layout()
    fig.savefig(output_dir / f"figure6_{model_name}.png", dpi=150)
    plt.close(fig)

    # Save data
    output = {
        "model_name": model_name,
        "ratios": ratios,
        "attention_layers": attn_layers,
        "layer_mean_curves": layer_mean,
        "num_samples": len(all_samples),
    }
    with open(output_dir / f"figure6_{model_name}.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"[{model_name}] Figure 6 saved: {output_dir / f'figure6_{model_name}.png'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce CacheBlend Figure 6")
    parser.add_argument("--model-id", type=str, required=True)
    parser.add_argument("--model-name", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--num-chunks", type=int, default=6)
    parser.add_argument("--max-tokens-per-chunk", type=int, default=128)
    parser.add_argument("--ratios", type=str, default="0.0,0.05,0.10,0.15,0.20,0.30,0.50,0.80,1.0")
    parser.add_argument("--output-dir", type=str, default="CacheBlendSSM/runs/figure6")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Fig6Config(
        model_id=args.model_id,
        model_name=args.model_name,
        device=args.device,
        dtype=args.dtype,
        seed=args.seed,
        num_samples=args.num_samples,
        num_chunks=args.num_chunks,
        max_tokens_per_chunk=args.max_tokens_per_chunk,
        output_dir=args.output_dir,
    )
    ratios = [float(x) for x in args.ratios.split(",")]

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

    attn_layers = get_attention_layer_indices(model)
    print(f"[{cfg.model_name}] Attention layers: {attn_layers}")

    all_samples = []
    for idx, instance in enumerate(tqdm(instances, desc=f"Fig6-{cfg.model_name}")):
        try:
            result = process_sample(model, tokenizer, instance, cfg.device, ratios, attn_layers)
            all_samples.append(result)
        except Exception as e:
            print(f"  Sample {idx} failed: {e}")
            import traceback
            traceback.print_exc()

    if not all_samples:
        print(f"[{cfg.model_name}] ERROR: No samples succeeded!")
        return

    aggregate_and_plot(all_samples, attn_layers, ratios, cfg.model_name, out_dir)
    print(f"[{cfg.model_name}] Done. Processed {len(all_samples)} samples.")


if __name__ == "__main__":
    main()
