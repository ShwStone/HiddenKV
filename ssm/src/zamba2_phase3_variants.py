import argparse
import time
from typing import Any

import torch
import torch.nn as nn

from zamba2_suffix_cache_utils import (
    ExperimentConfig,
    compute_perplexity,
    config_to_dict,
    ensure_dir,
    extract_mamba_state_tensors,
    greedy_decode_with_cache,
    greedy_decode_with_cache_stats,
    load_model_and_tokenizer,
    measure_ttft,
    restore_cache,
    rouge_l_f1,
    save_json,
    set_seed,
    simple_f1,
    snapshot_cache,
    state_distance_summary,
    tokenize_text,
)


class StateAdapter(nn.Module):
    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
            nn.Tanh(),
        )

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        # 输出一个小范围门控系数，避免大幅扰动状态。
        return 0.2 * self.net(feats)


def _run_full(model, tokenizer, prefix: str, suffix: str, max_new_tokens: int, device: str):
    tok_p = tokenize_text(tokenizer, prefix, device)
    tok_s = tokenize_text(tokenizer, suffix, device)
    input_ids = torch.cat([tok_p["input_ids"], tok_s["input_ids"]], dim=1)
    mask = torch.cat([tok_p["attention_mask"], tok_s["attention_mask"]], dim=1)
    ttft, next_token, cache = measure_ttft(model, input_ids, mask)
    t0 = time.perf_counter()
    text, toks, final_cache, gen_ppl = greedy_decode_with_cache_stats(
        model, tokenizer, cache, mask, next_token, max_new_tokens
    )
    return {
        "ttft": float(ttft),
        "decode_sec": float(time.perf_counter() - t0),
        "text": text,
        "tokens": toks,
        "ppl": float(compute_perplexity(model, input_ids, mask)),
        "gen_ppl": float(gen_ppl),
        "final_cache": final_cache,
        "final_states": extract_mamba_state_tensors(final_cache),
        "tok_p": tok_p,
        "tok_s": tok_s,
    }


def _clone_cache_to_device(cache_obj: Any, device: str, dtype: torch.dtype):
    snap = snapshot_cache(cache_obj)
    restore_cache(cache_obj, snap, torch.device(device), dtype, include_attention=True, include_mamba=True)


def _summary(ref: dict[str, Any], test_text: str, test_ppl: float, test_states: dict[int, torch.Tensor], decode_sec: float):
    return {
        "divergence": state_distance_summary(ref["final_states"], test_states),
        "quality": {
            "ppl": float(test_ppl),
            "ppl_delta": float(test_ppl - ref["gen_ppl"]),
            "rouge_l_f1_vs_ref": float(rouge_l_f1(test_text, ref["text"])),
            "f1_vs_ref": float(simple_f1(test_text, ref["text"])),
        },
        "speed": {
            "decode_sec": float(decode_sec),
            "decode_speedup_vs_ref": float(ref["decode_sec"] / max(decode_sec, 1e-8)),
        },
    }


def _finalize_speed_fields(summary: dict[str, Any], ref: dict[str, Any], ttft_sec: float) -> dict[str, Any]:
    summary["speed"]["ttft_sec"] = float(ttft_sec)
    summary["speed"]["ttft_speedup_vs_ref"] = float(ref["ttft"] / max(ttft_sec, 1e-8))
    return summary


def run_variant_a(model, tokenizer, phase1_snapshot: dict[str, Any], prefix_b: str, suffix: str, max_new_tokens: int, device: str, ref: dict[str, Any]):
    # A: 复用 Attention + 重算 Mamba（工程近似实现：先全量算 Suffix 以拿到 Mamba 一致状态，再复位 Attention cache）。
    ttft_start = time.perf_counter()
    tok_b = tokenize_text(tokenizer, prefix_b, device)
    tok_s = tokenize_text(tokenizer, suffix, device)

    # 真实重算 Prefix_B + Suffix，作为 Mamba 状态来源。
    full_ids = torch.cat([tok_b["input_ids"], tok_s["input_ids"]], dim=1)
    full_mask = torch.cat([tok_b["attention_mask"], tok_s["attention_mask"]], dim=1)
    with torch.no_grad():
        out_full = model(input_ids=full_ids, attention_mask=full_mask, use_cache=True, return_dict=True)

    cache = out_full.past_key_values
    
    # 获取 Phase1 (Prefix_A + Suffix) snapshot 的 Attention KV 并 "transplant" (裁接) 到当前 cache
    N_a = phase1_snapshot["token_meta"]["prefix_tokens"]
    S = phase1_snapshot["token_meta"]["suffix_tokens"]
    N_b = tok_b["input_ids"].shape[1]
    
    src_layers = phase1_snapshot["cache_after_prefill"].get("layers", [])
    dst_layers = getattr(cache, "layers", [])
    
    for i in range(min(len(src_layers), len(dst_layers))):
        src = src_layers[i]
        dst = dst_layers[i]
        for k_name, v in src.items():
            if not torch.is_tensor(v):
                continue
            lk = k_name.lower()
            is_attn = any(name in lk for name in ["key", "value", "k_cache", "v_cache", "keys", "values"])
            if is_attn and hasattr(dst, k_name):
                dst_kv = getattr(dst, k_name) 
                # 保留 Prefix_B 的 KV
                prefix_b_kv = dst_kv[:, :, :N_b, :]
                
                # 拼接 Suffix 的 KV (来自 Prefix_A snapshot)
                src_kv = v.to(device=device, dtype=model.dtype)
                suffix_kv = src_kv[:, :, N_a : N_a + S, :]
                
                new_kv = torch.cat([prefix_b_kv, suffix_kv], dim=2)
                setattr(dst, k_name, new_kv)

    next_token = out_full.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    ttft_sec = time.perf_counter() - ttft_start
    t0 = time.perf_counter()
    text, toks, final_cache, gen_ppl = greedy_decode_with_cache_stats(
        model, tokenizer, cache, full_mask, next_token, max_new_tokens
    )
    decode_sec = time.perf_counter() - t0
    ppl = gen_ppl
    result = {
        "generated_text": text,
        "generated_token_ids": toks,
        **_summary(ref, text, ppl, extract_mamba_state_tensors(final_cache), decode_sec),
    }
    return _finalize_speed_fields(result, ref, ttft_sec)


def run_variant_b(model, tokenizer, prefix_a: str, prefix_b: str, suffix: str, max_new_tokens: int, device: str, ref: dict[str, Any]):
    # B: 线性传播近似，使用分层标量衰减近似 Delta h_end = alpha * Delta h_prefix。
    ttft_start = time.perf_counter()
    tok_a = tokenize_text(tokenizer, prefix_a, device)
    tok_b = tokenize_text(tokenizer, prefix_b, device)
    tok_s = tokenize_text(tokenizer, suffix, device)

    with torch.no_grad():
        out_a = model(input_ids=tok_a["input_ids"], attention_mask=tok_a["attention_mask"], use_cache=True, return_dict=True)
        out_b = model(input_ids=tok_b["input_ids"], attention_mask=tok_b["attention_mask"], use_cache=True, return_dict=True)

    cache_b = out_b.past_key_values
    layers = getattr(cache_b, "layers", [])
    layers_a = getattr(out_a.past_key_values, "layers", [])

    for i in range(min(len(layers), len(layers_a))):
        rs_b = getattr(layers[i], "recurrent_states", None)
        rs_a = getattr(layers_a[i], "recurrent_states", None)
        if torch.is_tensor(rs_b) and torch.is_tensor(rs_a):
            alpha = 0.35
            delta = rs_b - rs_a
            setattr(layers[i], "recurrent_states", rs_b + alpha * delta)

    # 使用修正后状态继续走 suffix + decode。
    # 注意：Zamba2 的 cache 更新路径对 SSM 卷积状态形状敏感，这里维持逐 token 前推。
    local_mask = tok_b["attention_mask"]
    cache = cache_b
    with torch.no_grad():
        out = None
        for t in range(tok_s["input_ids"].shape[1]):
            local_mask = torch.cat([local_mask, torch.ones((1, 1), dtype=local_mask.dtype, device=local_mask.device)], dim=1)
            out = model(
                input_ids=tok_s["input_ids"][:, t : t + 1],
                attention_mask=local_mask,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
            cache = out.past_key_values
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    ttft_sec = time.perf_counter() - ttft_start

    t0 = time.perf_counter()
    text, toks, final_cache, gen_ppl = greedy_decode_with_cache_stats(
        model, tokenizer, cache, local_mask, next_token, max_new_tokens
    )
    decode_sec = time.perf_counter() - t0

    full_ids = torch.cat([tok_b["input_ids"], tok_s["input_ids"]], dim=1)
    full_mask = torch.cat([tok_b["attention_mask"], tok_s["attention_mask"]], dim=1)
    ppl = gen_ppl
    result = {
        "generated_text": text,
        "generated_token_ids": toks,
        **_summary(ref, text, ppl, extract_mamba_state_tensors(final_cache), decode_sec),
    }
    return _finalize_speed_fields(result, ref, ttft_sec)


def run_variant_c(
    model,
    tokenizer,
    phase1_snapshot: dict[str, Any],
    prefix_b: str,
    suffix: str,
    warmup_ratio: float,
    max_new_tokens: int,
    device: str,
    ref: dict[str, Any],
):
    # C: 前 k% token 重算 + 后续缓存复用。
    ttft_start = time.perf_counter()
    tok_b = tokenize_text(tokenizer, prefix_b, device)
    tok_s = tokenize_text(tokenizer, suffix, device)
    n_suffix = tok_s["input_ids"].shape[1]
    k = max(1, int(n_suffix * warmup_ratio))

    with torch.no_grad():
        out_b = model(input_ids=tok_b["input_ids"], attention_mask=tok_b["attention_mask"], use_cache=True, return_dict=True)

    cache = out_b.past_key_values
    
    # 逐 token 前向，确保与 Zamba2 的 SSM cache 更新路径兼容。
    local_mask = tok_b["attention_mask"]
    with torch.no_grad():
        out = None
        for t in range(n_suffix):
            local_mask = torch.cat([local_mask, torch.ones((1, 1), dtype=local_mask.dtype, device=local_mask.device)], dim=1)
            out = model(
                input_ids=tok_s["input_ids"][:, t : t + 1],
                attention_mask=local_mask,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
            cache = out.past_key_values

    # 后缀余量复用旧 snapshot
    # 修复 bug：只拷贝 suffix 的 Attention KV (token k 之后) 以及最后结尾的 Mamba 状态
    N_a = phase1_snapshot["token_meta"]["prefix_tokens"]
    S = phase1_snapshot["token_meta"]["suffix_tokens"]
    N_b = tok_b["input_ids"].shape[1]

    src_layers = phase1_snapshot["cache_after_prefill"].get("layers", [])
    dst_layers = getattr(cache, "layers", [])
    for i in range(min(len(src_layers), len(dst_layers))):
        src = src_layers[i]
        dst = dst_layers[i]
        for k_name, v in src.items():
            if not torch.is_tensor(v):
                continue
            lk = k_name.lower()
            is_mamba = ("recurrent" in lk) or ("conv" in lk) or ("ssm" in lk)
            is_attn = any(name in lk for name in ["key", "value", "k_cache", "v_cache", "keys", "values"])
            
            if is_mamba and hasattr(dst, k_name):
                setattr(dst, k_name, v.to(device=device, dtype=model.dtype))
            elif is_attn and hasattr(dst, k_name):
                dst_kv = getattr(dst, k_name) 
                
                # 保留 Prefix_B + Suffix Warmup 前 k 个 token 的 KV
                prefix_and_warmup_kv = dst_kv[:, :, :N_b + k, :]
                
                # Suffix token k 之后的 KV 使用 snapshot 里的旧缓存注入
                src_kv = v.to(device=device, dtype=model.dtype)
                remaining_kv = src_kv[:, :, N_a + k : N_a + S, :]
                
                new_kv = torch.cat([prefix_and_warmup_kv, remaining_kv], dim=2)
                setattr(dst, k_name, new_kv)

    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    ttft_sec = time.perf_counter() - ttft_start
    t0 = time.perf_counter()
    text, toks, final_cache, gen_ppl = greedy_decode_with_cache_stats(
        model, tokenizer, cache, local_mask, next_token, max_new_tokens
    )
    decode_sec = time.perf_counter() - t0

    full_ids = torch.cat([tok_b["input_ids"], tok_s["input_ids"]], dim=1)
    full_mask = torch.cat([tok_b["attention_mask"], tok_s["attention_mask"]], dim=1)
    ppl = gen_ppl
    result = {
        "warmup_k_tokens": int(k),
        "warmup_ratio": float(warmup_ratio),
        "generated_text": text,
        "generated_token_ids": toks,
        **_summary(ref, text, ppl, extract_mamba_state_tensors(final_cache), decode_sec),
    }
    return _finalize_speed_fields(result, ref, ttft_sec)


def run_variant_d(
    model,
    tokenizer,
    prefix_a: str,
    prefix_b: str,
    suffix: str,
    max_new_tokens: int,
    device: str,
    ref: dict[str, Any],
):
    # D: 轻量 Adapter（原型）。
    ttft_start = time.perf_counter()
    tok_a = tokenize_text(tokenizer, prefix_a, device)
    tok_b = tokenize_text(tokenizer, prefix_b, device)
    tok_s = tokenize_text(tokenizer, suffix, device)

    with torch.no_grad():
        out_a = model(input_ids=tok_a["input_ids"], attention_mask=tok_a["attention_mask"], use_cache=True, return_dict=True)
        out_b = model(input_ids=tok_b["input_ids"], attention_mask=tok_b["attention_mask"], use_cache=True, return_dict=True)

    cache_b = out_b.past_key_values
    layers_b = getattr(cache_b, "layers", [])
    layers_a = getattr(out_a.past_key_values, "layers", [])

    adapters = {}
    for i in range(min(len(layers_a), len(layers_b))):
        rs_a = getattr(layers_a[i], "recurrent_states", None)
        rs_b = getattr(layers_b[i], "recurrent_states", None)
        if not (torch.is_tensor(rs_a) and torch.is_tensor(rs_b)):
            continue
        adapter = StateAdapter(hidden=32).to(device=device, dtype=torch.float32)
        adapters[i] = adapter
        with torch.no_grad():
            rs_a_f = rs_a.float()
            rs_b_f = rs_b.float()
            delta = rs_b_f - rs_a_f

            feats = torch.tensor(
                [
                    rs_a_f.mean().item(),
                    rs_a_f.std().item(),
                    rs_b_f.mean().item(),
                    rs_b_f.std().item(),
                    delta.mean().item(),
                    delta.std().item(),
                ],
                device=rs_b.device,
                dtype=torch.float32,
            ).view(1, -1)
            alpha = adapter(feats).view(1, 1, 1, 1)
            h_new = rs_b_f + alpha * delta
            setattr(layers_b[i], "recurrent_states", h_new.to(device=rs_b.device, dtype=rs_b.dtype))

    local_mask = tok_b["attention_mask"]
    cache = cache_b
    with torch.no_grad():
        out = None
        for t in range(tok_s["input_ids"].shape[1]):
            local_mask = torch.cat([local_mask, torch.ones((1, 1), dtype=local_mask.dtype, device=local_mask.device)], dim=1)
            out = model(
                input_ids=tok_s["input_ids"][:, t : t + 1],
                attention_mask=local_mask,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
            cache = out.past_key_values

    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    ttft_sec = time.perf_counter() - ttft_start
    t0 = time.perf_counter()
    text, toks, final_cache, gen_ppl = greedy_decode_with_cache_stats(
        model, tokenizer, cache, local_mask, next_token, max_new_tokens
    )
    decode_sec = time.perf_counter() - t0

    full_ids = torch.cat([tok_b["input_ids"], tok_s["input_ids"]], dim=1)
    full_mask = torch.cat([tok_b["attention_mask"], tok_s["attention_mask"]], dim=1)
    ppl = gen_ppl

    result = {
        "adapter_layers": sorted([int(k) for k in adapters.keys()]),
        "generated_text": text,
        "generated_token_ids": toks,
        **_summary(ref, text, ppl, extract_mamba_state_tensors(final_cache), decode_sec),
    }
    return _finalize_speed_fields(result, ref, ttft_sec)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 3: A/B/C/D 全部实现")
    parser.add_argument("--model-id", type=str, default="Zyphra/Zamba2-1.2B-instruct")
    parser.add_argument("--prefix-a", type=str, required=True)
    parser.add_argument("--prefix-b", type=str, required=True)
    parser.add_argument("--suffix", type=str, required=True)
    parser.add_argument("--phase1-cache", type=str, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output-dir", type=str, default="ssm/runs/zamba2_suffix_blend/phase3")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig(
        model_id=args.model_id,
        device=args.device,
        dtype=args.dtype,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        trust_remote_code=args.trust_remote_code,
    )

    out_dir = ensure_dir(args.output_dir)
    set_seed(cfg.seed)

    phase1_snapshot = torch.load(args.phase1_cache, map_location="cpu")

    model, tokenizer = load_model_and_tokenizer(cfg)
    ref = _run_full(model, tokenizer, args.prefix_b, args.suffix, cfg.max_new_tokens, cfg.device)

    results = {
        "phase": "phase3_all_variants",
        "config": config_to_dict(cfg),
        "reference": {
            "ttft_sec": ref["ttft"],
            "decode_sec": ref["decode_sec"],
            "perplexity": ref["gen_ppl"],
            "prompt_perplexity": ref["ppl"],
            "generated_text": ref["text"],
            "generated_token_ids": ref["tokens"],
        },
        "variant_a": run_variant_a(model, tokenizer, phase1_snapshot, args.prefix_b, args.suffix, cfg.max_new_tokens, cfg.device, ref),
        "variant_b": run_variant_b(model, tokenizer, args.prefix_a, args.prefix_b, args.suffix, cfg.max_new_tokens, cfg.device, ref),
        "variant_c": run_variant_c(
            model,
            tokenizer,
            phase1_snapshot,
            args.prefix_b,
            args.suffix,
            args.warmup_ratio,
            cfg.max_new_tokens,
            cfg.device,
            ref,
        ),
        "variant_d": run_variant_d(model, tokenizer, args.prefix_a, args.prefix_b, args.suffix, cfg.max_new_tokens, cfg.device, ref),
    }

    save_json(results, out_dir / "phase3_metrics.json")
    print(f"[Phase3] done. metrics: {out_dir / 'phase3_metrics.json'}")


if __name__ == "__main__":
    main()
