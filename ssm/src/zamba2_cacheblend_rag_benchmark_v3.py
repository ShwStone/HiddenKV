import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm

from zamba2_suffix_cache_utils import (
    ExperimentConfig,
    extract_mamba_state_tensors,
    greedy_decode_with_cache_stats,
    load_model_and_tokenizer,
    maybe_sync,
    rouge_l_f1,
    set_seed,
    snapshot_cache,
    state_distance_summary,
    tokenize_text,
)


@dataclass
class RuntimeConfig:
    num_samples: int
    min_input_len: int
    max_input_len: int
    dataset_seed: int
    max_new_tokens: int
    warmup_ratio: float
    linear_alpha: float
    model_id: str
    device: str
    dtype: str
    trust_remote_code: bool


def _select_samples(dataset, num_samples: int, min_len: int, max_len: int, seed: int):
    candidates = [item for item in dataset if min_len < len(item["input"]) < max_len]
    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates[:num_samples]


def _attn_attr_name(name: str) -> tuple[bool, bool]:
    lower = name.lower()
    is_key = any(k in lower for k in ["k_cache", "key", "keys"])
    is_val = any(k in lower for k in ["v_cache", "value", "values"])
    return is_key, is_val


def _mamba_attr_name(name: str) -> bool:
    lower = name.lower()
    return ("recurrent" in lower) or ("conv" in lower) or ("ssm" in lower)


def _rope_shift_keys(keys: torch.Tensor, shift: int, theta: float = 10000.0) -> torch.Tensor:
    """Apply incremental RoPE rotation by `shift` positions on cached keys.

    This assumes standard pairwise RoPE over the last dimension.
    """
    if shift == 0:
        return keys
    if keys.shape[-1] < 2:
        return keys

    d = keys.shape[-1]
    rot_dim = (d // 2) * 2
    half = rot_dim // 2
    if half == 0:
        return keys

    x_rot = keys[..., :rot_dim]
    x_pass = keys[..., rot_dim:]

    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]

    device = keys.device
    dtype = keys.dtype if keys.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64) else torch.float32

    freq_idx = torch.arange(half, device=device, dtype=torch.float32)
    inv_freq = torch.pow(torch.tensor(theta, device=device, dtype=torch.float32), -2.0 * freq_idx / float(rot_dim))
    angle = float(shift) * inv_freq

    cos = torch.cos(angle).to(dtype=dtype).view(1, 1, 1, half)
    sin = torch.sin(angle).to(dtype=dtype).view(1, 1, 1, half)

    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    y_rot = torch.cat([y1, y2], dim=-1)
    return torch.cat([y_rot, x_pass], dim=-1)


def _build_phase1_snapshot(model, tokenizer, suffix: str, device: str) -> dict[str, Any]:
    tok_s = tokenize_text(tokenizer, suffix, device)
    ids = tok_s["input_ids"]
    mask = tok_s["attention_mask"]
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=mask, use_cache=True, return_dict=True)
    return {
        "cache_after_prefill": snapshot_cache(out.past_key_values),
        "token_meta": {
            "prefix_tokens": 0,
            "suffix_tokens": int(tok_s["input_ids"].shape[1]),
            "total_tokens": int(ids.shape[1]),
        },
    }


def _prefill_prefix_cache(model, prefix_ids: torch.Tensor, prefix_mask: torch.Tensor):
    with torch.no_grad():
        out = model(input_ids=prefix_ids, attention_mask=prefix_mask, use_cache=True, return_dict=True)
    return out.past_key_values


def _forward_tokens_stepwise(
    model,
    cache,
    base_mask: torch.Tensor,
    tokens: torch.Tensor,
):
    """Advance cache one token at a time for models that require step decoding with cache."""
    local_mask = base_mask
    last_out = None
    with torch.no_grad():
        for j in range(tokens.shape[1]):
            local_mask = torch.cat(
                [
                    local_mask,
                    torch.ones((local_mask.size(0), 1), device=local_mask.device, dtype=local_mask.dtype),
                ],
                dim=1,
            )
            token_j = tokens[:, j : j + 1]
            out = model(
                input_ids=token_j,
                attention_mask=local_mask,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
            cache = out.past_key_values
            last_out = out
    return cache, local_mask, last_out


def _decode_after_ttft(
    model,
    tokenizer,
    cache,
    context_mask: torch.Tensor,
    next_token: torch.Tensor,
    max_new_tokens: int,
) -> tuple[float, str, list[int], Any, float]:
    maybe_sync(str(context_mask.device))
    t0 = time.perf_counter()
    text, toks, final_cache, gen_ppl = greedy_decode_with_cache_stats(
        model,
        tokenizer,
        cache,
        context_mask,
        next_token,
        max_new_tokens,
    )
    maybe_sync(str(context_mask.device))
    decode_sec = time.perf_counter() - t0
    return decode_sec, text, toks, final_cache, gen_ppl


def _run_ref_full_suffix(
    model,
    tokenizer,
    prefix_ids: torch.Tensor,
    prefix_mask: torch.Tensor,
    suffix_ids: torch.Tensor,
    suffix_mask: torch.Tensor,
    max_new_tokens: int,
):
    cache_prefix = _prefill_prefix_cache(model, prefix_ids, prefix_mask)

    maybe_sync(str(prefix_ids.device))
    t0 = time.perf_counter()
    cache, full_mask, out = _forward_tokens_stepwise(
        model=model,
        cache=cache_prefix,
        base_mask=prefix_mask,
        tokens=suffix_ids,
    )
    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    maybe_sync(str(prefix_ids.device))
    ttft_sec = time.perf_counter() - t0

    decode_sec, text, toks, final_cache, gen_ppl = _decode_after_ttft(
        model,
        tokenizer,
        cache,
        full_mask,
        next_token,
        max_new_tokens,
    )

    return {
        "ttft_sec": float(ttft_sec),
        "decode_sec": float(decode_sec),
        "generated_text": text,
        "generated_token_ids": toks,
        "gen_ppl": float(gen_ppl),
        "final_states": extract_mamba_state_tensors(final_cache),
    }


def _replace_suffix_attention_with_snapshot(
    cache,
    phase1_snapshot: dict[str, Any],
    dst_prefix_tokens: int,
):
    n_src_prefix = int(phase1_snapshot["token_meta"]["prefix_tokens"])
    n_suffix = int(phase1_snapshot["token_meta"]["suffix_tokens"])
    shift = dst_prefix_tokens - n_src_prefix

    src_layers = phase1_snapshot["cache_after_prefill"].get("layers", [])
    dst_layers = getattr(cache, "layers", [])
    n = min(len(src_layers), len(dst_layers))

    for i in range(n):
        src = src_layers[i]
        dst = dst_layers[i]
        for key, value in src.items():
            if not torch.is_tensor(value) or not hasattr(dst, key):
                continue
            is_k, is_v = _attn_attr_name(key)
            if not (is_k or is_v):
                continue

            dst_kv = getattr(dst, key)
            if not torch.is_tensor(dst_kv) or dst_kv.ndim != 4:
                continue

            src_kv = value.to(device=dst_kv.device, dtype=dst_kv.dtype)
            suffix_kv = src_kv[:, :, n_src_prefix : n_src_prefix + n_suffix, :]
            if is_k:
                suffix_kv = _rope_shift_keys(suffix_kv, shift=shift)
            prefix_kv = dst_kv[:, :, :dst_prefix_tokens, :]
            new_kv = torch.cat([prefix_kv, suffix_kv], dim=2)
            setattr(dst, key, new_kv)


def _run_variant_a(
    model,
    tokenizer,
    phase1_snapshot: dict[str, Any],
    prefix_ids: torch.Tensor,
    prefix_mask: torch.Tensor,
    suffix_ids: torch.Tensor,
    suffix_mask: torch.Tensor,
    max_new_tokens: int,
):
    """A: Suffix full recompute for Mamba consistency + Attention cache transplant."""
    cache_prefix = _prefill_prefix_cache(model, prefix_ids, prefix_mask)

    maybe_sync(str(prefix_ids.device))
    t0 = time.perf_counter()
    cache, full_mask, out = _forward_tokens_stepwise(
        model=model,
        cache=cache_prefix,
        base_mask=prefix_mask,
        tokens=suffix_ids,
    )
    _replace_suffix_attention_with_snapshot(cache, phase1_snapshot, dst_prefix_tokens=prefix_ids.shape[1])
    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    maybe_sync(str(prefix_ids.device))
    ttft_sec = time.perf_counter() - t0

    decode_sec, text, toks, final_cache, gen_ppl = _decode_after_ttft(
        model,
        tokenizer,
        cache,
        full_mask,
        next_token,
        max_new_tokens,
    )
    return {
        "ttft_sec": float(ttft_sec),
        "decode_sec": float(decode_sec),
        "generated_text": text,
        "generated_token_ids": toks,
        "gen_ppl": float(gen_ppl),
        "final_states": extract_mamba_state_tensors(final_cache),
    }


def _run_variant_b(
    model,
    tokenizer,
    phase1_snapshot: dict[str, Any],
    prefix_ids: torch.Tensor,
    prefix_mask: torch.Tensor,
    suffix_ids: torch.Tensor,
    suffix_mask: torch.Tensor,
    max_new_tokens: int,
    linear_alpha: float,
):
    """B: Linear state shift from suffix-only offline prior."""
    cache = _prefill_prefix_cache(model, prefix_ids, prefix_mask)
    layers = getattr(cache, "layers", [])
    layers_s = phase1_snapshot["cache_after_prefill"].get("layers", [])
    n = min(len(layers), len(layers_s))

    maybe_sync(str(prefix_ids.device))
    t0 = time.perf_counter()

    for i in range(n):
        rs_b = getattr(layers[i], "recurrent_states", None)
        rs_s = layers_s[i].get("recurrent_states", None)
        if torch.is_tensor(rs_b) and torch.is_tensor(rs_s):
            rs_s = rs_s.to(device=rs_b.device, dtype=rs_b.dtype)
            delta = rs_s - rs_b
            setattr(layers[i], "recurrent_states", rs_b + float(linear_alpha) * delta)

    cache, full_mask, out = _forward_tokens_stepwise(
        model=model,
        cache=cache,
        base_mask=prefix_mask,
        tokens=suffix_ids,
    )
    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    maybe_sync(str(prefix_ids.device))
    ttft_sec = time.perf_counter() - t0

    decode_sec, text, toks, final_cache, gen_ppl = _decode_after_ttft(
        model,
        tokenizer,
        cache,
        full_mask,
        next_token,
        max_new_tokens,
    )
    return {
        "ttft_sec": float(ttft_sec),
        "decode_sec": float(decode_sec),
        "generated_text": text,
        "generated_token_ids": toks,
        "gen_ppl": float(gen_ppl),
        "final_states": extract_mamba_state_tensors(final_cache),
    }


def _graft_suffix_tail_to_cache(
    cache,
    phase1_snapshot: dict[str, Any],
    dst_prefix_tokens: int,
    warmup_tokens: int,
    suffix_tokens: int,
):
    """Keep [prefix + warmup] from current cache, append snapshot KV for [warmup, suffix-1)."""
    n_src_prefix = int(phase1_snapshot["token_meta"]["prefix_tokens"])
    shift = dst_prefix_tokens - n_src_prefix

    src_layers = phase1_snapshot["cache_after_prefill"].get("layers", [])
    dst_layers = getattr(cache, "layers", [])
    n = min(len(src_layers), len(dst_layers))

    for i in range(n):
        src = src_layers[i]
        dst = dst_layers[i]
        for key, value in src.items():
            if not torch.is_tensor(value) or not hasattr(dst, key):
                continue
            is_k, is_v = _attn_attr_name(key)
            if not (is_k or is_v):
                continue

            dst_kv = getattr(dst, key)
            if not torch.is_tensor(dst_kv) or dst_kv.ndim != 4:
                continue

            src_kv = value.to(device=dst_kv.device, dtype=dst_kv.dtype)
            prefix_warm = dst_kv[:, :, : dst_prefix_tokens + warmup_tokens, :]

            tail_start = n_src_prefix + warmup_tokens
            tail_end = n_src_prefix + max(suffix_tokens - 1, warmup_tokens)
            tail = src_kv[:, :, tail_start:tail_end, :]
            if is_k:
                tail = _rope_shift_keys(tail, shift=shift)
            new_kv = torch.cat([prefix_warm, tail], dim=2)
            setattr(dst, key, new_kv)


def _run_variant_c(
    model,
    tokenizer,
    phase1_snapshot: dict[str, Any],
    prefix_ids: torch.Tensor,
    prefix_mask: torch.Tensor,
    suffix_ids: torch.Tensor,
    suffix_mask: torch.Tensor,
    max_new_tokens: int,
    warmup_ratio: float,
):
    """C: Warmup recompute + tail KV graft.

    Online path recomputes only the first K suffix tokens. Remaining suffix KV is grafted
    from phase1 snapshot; then we run the last suffix token once to obtain next-token logits.
    """
    cache = _prefill_prefix_cache(model, prefix_ids, prefix_mask)
    n_suffix = int(suffix_ids.shape[1])
    k = max(1, min(n_suffix, int(math.floor(n_suffix * warmup_ratio))))

    maybe_sync(str(prefix_ids.device))
    t0 = time.perf_counter()

    if k > 0:
        warm_ids = suffix_ids[:, :k]
        cache, warm_mask, out_warm = _forward_tokens_stepwise(
            model=model,
            cache=cache,
            base_mask=prefix_mask,
            tokens=warm_ids,
        )

    if n_suffix > 1 and k < n_suffix:
        _graft_suffix_tail_to_cache(
            cache=cache,
            phase1_snapshot=phase1_snapshot,
            dst_prefix_tokens=int(prefix_ids.shape[1]),
            warmup_tokens=int(k),
            suffix_tokens=int(n_suffix),
        )

        full_mask = torch.cat([prefix_mask, suffix_mask], dim=1)
        last_token = suffix_ids[:, -1:]
        with torch.no_grad():
            out_last = model(
                input_ids=last_token,
                attention_mask=full_mask,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
        out = out_last
    else:
        out = out_warm
        full_mask = torch.cat([prefix_mask, suffix_mask], dim=1)

    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    maybe_sync(str(prefix_ids.device))
    ttft_sec = time.perf_counter() - t0

    decode_sec, text, toks, final_cache, gen_ppl = _decode_after_ttft(
        model,
        tokenizer,
        out.past_key_values,
        full_mask,
        next_token,
        max_new_tokens,
    )

    return {
        "ttft_sec": float(ttft_sec),
        "decode_sec": float(decode_sec),
        "generated_text": text,
        "generated_token_ids": toks,
        "gen_ppl": float(gen_ppl),
        "warmup_k_tokens": int(k),
        "warmup_ratio": float(warmup_ratio),
        "final_states": extract_mamba_state_tensors(final_cache),
    }


def _run_variant_d(
    model,
    tokenizer,
    phase1_snapshot: dict[str, Any],
    prefix_ids: torch.Tensor,
    prefix_mask: torch.Tensor,
    suffix_ids: torch.Tensor,
    suffix_mask: torch.Tensor,
    max_new_tokens: int,
):
    """D: Deterministic lightweight state adapter from suffix-only prior."""
    cache = _prefill_prefix_cache(model, prefix_ids, prefix_mask)
    layers_b = getattr(cache, "layers", [])
    layers_s = phase1_snapshot["cache_after_prefill"].get("layers", [])

    maybe_sync(str(prefix_ids.device))
    t0 = time.perf_counter()

    adapter_layers: list[int] = []
    for i in range(min(len(layers_s), len(layers_b))):
        rs_s = layers_s[i].get("recurrent_states", None)
        rs_b = getattr(layers_b[i], "recurrent_states", None)
        if not (torch.is_tensor(rs_s) and torch.is_tensor(rs_b)):
            continue

        with torch.no_grad():
            rs_s_f = rs_s.to(device=rs_b.device, dtype=rs_b.dtype).float()
            rs_b_f = rs_b.float()
            delta = rs_s_f - rs_b_f
            denom = rs_s_f.std() + rs_b_f.std() + 1e-6
            alpha = 0.2 * torch.tanh(delta.mean() / denom)
            h_new = rs_b_f + alpha * delta
            setattr(layers_b[i], "recurrent_states", h_new.to(device=rs_b.device, dtype=rs_b.dtype))
            adapter_layers.append(i)

    cache, full_mask, out = _forward_tokens_stepwise(
        model=model,
        cache=cache,
        base_mask=prefix_mask,
        tokens=suffix_ids,
    )
    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    maybe_sync(str(prefix_ids.device))
    ttft_sec = time.perf_counter() - t0

    decode_sec, text, toks, final_cache, gen_ppl = _decode_after_ttft(
        model,
        tokenizer,
        cache,
        full_mask,
        next_token,
        max_new_tokens,
    )

    return {
        "ttft_sec": float(ttft_sec),
        "decode_sec": float(decode_sec),
        "generated_text": text,
        "generated_token_ids": toks,
        "gen_ppl": float(gen_ppl),
        "adapter_layers": sorted([int(x) for x in set(adapter_layers)]),
        "final_states": extract_mamba_state_tensors(final_cache),
    }


def _variant_payload(ref: dict[str, Any], variant: dict[str, Any], ground_truth: str) -> dict[str, Any]:
    ttft_speedup = ref["ttft_sec"] / max(variant["ttft_sec"], 1e-8)
    decode_speedup = ref["decode_sec"] / max(variant["decode_sec"], 1e-8)
    quality_retention = rouge_l_f1(variant["generated_text"], ref["generated_text"])
    rouge_gt = rouge_l_f1(variant["generated_text"], ground_truth)

    dist = state_distance_summary(ref["final_states"], variant["final_states"])

    row = {
        "ttft_sec": float(variant["ttft_sec"]),
        "ttft_speedup": float(ttft_speedup),
        "decode_sec": float(variant["decode_sec"]),
        "decode_speedup_vs_ref": float(decode_speedup),
        "quality_retention": float(quality_retention),
        "rouge_vs_ground_truth": float(rouge_gt),
        "ppl": float(variant["gen_ppl"]),
        "ppl_delta": float(variant["gen_ppl"] - ref["gen_ppl"]),
        "divergence": dist,
        "generated_text": variant["generated_text"],
    }

    if "warmup_k_tokens" in variant:
        row["warmup_k_tokens"] = int(variant["warmup_k_tokens"])
        row["warmup_ratio"] = float(variant["warmup_ratio"])
    if "adapter_layers" in variant:
        row["adapter_layers"] = variant["adapter_layers"]

    return row


def _integrity_assert(rows: list[dict[str, Any]]) -> None:
    required = [
        "A_Recompute",
        "B_Linear",
        "C_Warmup",
        "D_Adapter",
    ]
    for row in rows:
        variants = row.get("variants", {})
        for v in required:
            if v not in variants:
                raise ValueError(f"missing variant: {v}")
            for key in ["ttft_sec", "ttft_speedup", "quality_retention", "ppl_delta"]:
                val = variants[v].get(key)
                if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
                    raise ValueError(f"invalid value in {v}.{key}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rigorous CacheBlend-style benchmark (v3)")
    parser.add_argument("--model-id", type=str, default="Zyphra/Zamba2-1.2B-instruct")
    parser.add_argument("--num-samples", type=int, default=12)
    parser.add_argument("--min-input-len", type=int, default=200)
    parser.add_argument("--max-input-len", type=int, default=800)
    parser.add_argument("--dataset-seed", type=int, default=2026)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--warmup-ratio", type=float, default=0.2)
    parser.add_argument("--linear-alpha", type=float, default=0.35)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output", type=str, default="ssm/runs/zamba2_cacheblend_benchmark_v3.json")
    args = parser.parse_args()

    run_cfg = RuntimeConfig(
        num_samples=args.num_samples,
        min_input_len=args.min_input_len,
        max_input_len=args.max_input_len,
        dataset_seed=args.dataset_seed,
        max_new_tokens=args.max_new_tokens,
        warmup_ratio=args.warmup_ratio,
        linear_alpha=args.linear_alpha,
        model_id=args.model_id,
        device=args.device,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
    )

    model_cfg = ExperimentConfig(
        model_id=args.model_id,
        device=args.device,
        dtype=args.dtype,
        seed=args.dataset_seed,
        max_new_tokens=args.max_new_tokens,
        trust_remote_code=args.trust_remote_code,
    )

    set_seed(args.dataset_seed)

    print("[v3] loading model...")
    model, tokenizer = load_model_and_tokenizer(model_cfg)

    print("[v3] loading dataset...")
    ds = load_dataset("yahma/alpaca-cleaned")["train"]
    samples = _select_samples(ds, args.num_samples, args.min_input_len, args.max_input_len, args.dataset_seed)

    results: list[dict[str, Any]] = []

    for idx, sample in enumerate(tqdm(samples, desc="Rigorous Benchmark v3")):
        suffix = sample["input"] + "\n"
        prefix_b = (
            "Answer the following question based on the document: "
            + sample["instruction"]
            + "\n\nDocument Context:\n"
        )

        tok_b = tokenize_text(tokenizer, prefix_b, args.device)
        tok_s = tokenize_text(tokenizer, suffix, args.device)

        # Offline artifacts (not part of TTFT): suffix-only precompute snapshot.
        phase1_snapshot = _build_phase1_snapshot(model, tokenizer, suffix, args.device)

        ref = _run_ref_full_suffix(
            model,
            tokenizer,
            tok_b["input_ids"],
            tok_b["attention_mask"],
            tok_s["input_ids"],
            tok_s["attention_mask"],
            args.max_new_tokens,
        )

        va = _run_variant_a(
            model,
            tokenizer,
            phase1_snapshot,
            tok_b["input_ids"],
            tok_b["attention_mask"],
            tok_s["input_ids"],
            tok_s["attention_mask"],
            args.max_new_tokens,
        )

        vb = _run_variant_b(
            model,
            tokenizer,
            phase1_snapshot,
            tok_b["input_ids"],
            tok_b["attention_mask"],
            tok_s["input_ids"],
            tok_s["attention_mask"],
            args.max_new_tokens,
            linear_alpha=args.linear_alpha,
        )

        vc = _run_variant_c(
            model,
            tokenizer,
            phase1_snapshot,
            tok_b["input_ids"],
            tok_b["attention_mask"],
            tok_s["input_ids"],
            tok_s["attention_mask"],
            args.max_new_tokens,
            warmup_ratio=args.warmup_ratio,
        )

        vd = _run_variant_d(
            model,
            tokenizer,
            phase1_snapshot,
            tok_b["input_ids"],
            tok_b["attention_mask"],
            tok_s["input_ids"],
            tok_s["attention_mask"],
            args.max_new_tokens,
        )

        row = {
            "sample": int(idx),
            "instruction": sample["instruction"],
            "ref": {
                "ttft_sec": float(ref["ttft_sec"]),
                "decode_sec": float(ref["decode_sec"]),
                "gen_ppl": float(ref["gen_ppl"]),
                "rouge_vs_ground_truth": float(rouge_l_f1(ref["generated_text"], sample["output"])),
                "generated_text": ref["generated_text"],
            },
            "variants": {
                "A_Recompute": _variant_payload(ref, va, sample["output"]),
                "B_Linear": _variant_payload(ref, vb, sample["output"]),
                "C_Warmup": _variant_payload(ref, vc, sample["output"]),
                "D_Adapter": _variant_payload(ref, vd, sample["output"]),
            },
        }
        results.append(row)

    _integrity_assert(results)

    output = {
        "meta": {
            "runtime_config": asdict(run_cfg),
            "model_config": asdict(model_cfg),
            "dataset": "yahma/alpaca-cleaned",
            "scenario": "prefix cache prefilled, then suffix arrives, then continue decoding",
        },
        "samples": results,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"output": str(out_path), "num_samples": len(results)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
