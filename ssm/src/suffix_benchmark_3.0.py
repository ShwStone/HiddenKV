import argparse
import time
from typing import Any, Dict

import torch
import torch.nn as nn

from zamba2_suffix_cache_utils import (
    ExperimentConfig,
    extract_mamba_state_tensors,
    greedy_decode_with_cache_stats,
    load_model_and_tokenizer,
    set_seed,
    snapshot_cache,
    state_distance_summary,
    tokenize_text,
)


def mock_shift_rope(keys: torch.Tensor, shift: int) -> torch.Tensor:
    """
    Mock proxy for RoPE shifts.
    In actual implementation, we would apply RoPE given the `shift`.
    """
    return keys.clone()

def apply_scheme_0(model, tokenizer, prefix_b_ids, prefix_b_mask, suffix_ids, suffix_mask, max_new_tokens, device):
    """
    Scheme 0: Full recompute of suffix.
    """
    ttft_start = time.perf_counter()
    full_ids = torch.cat([prefix_b_ids, suffix_ids], dim=1)
    full_mask = torch.cat([prefix_b_mask, suffix_mask], dim=1)
    
    with torch.no_grad():
        out = model(input_ids=full_ids, attention_mask=full_mask, use_cache=True, return_dict=True)
        
    cache = out.past_key_values
    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    ttft_sec = time.perf_counter() - ttft_start
    
    t0 = time.perf_counter()
    text, toks, final_cache, gen_ppl = greedy_decode_with_cache_stats(
        model, tokenizer, cache, full_mask, next_token, max_new_tokens
    )
    decode_sec = time.perf_counter() - t0
    
    return {
        "scheme": "Scheme 0: Full recompute",
        "ttft_sec": ttft_sec,
        "decode_sec": decode_sec,
        "gen_ppl": gen_ppl,
        "generated_text": text,
        "final_states": extract_mamba_state_tensors(final_cache),
    }

def apply_scheme_1(model, tokenizer, phase1_snapshot: Dict[str, Any], prefix_b_ids, prefix_b_mask, suffix_ids, suffix_mask, max_new_tokens, device):
    """
    Scheme 1: KV Reuse - RoPE shift the KV cache of the suffix, append to prefix KV, 
    then recompute only the Mamba state over the suffix tokens.
    """
    ttft_start = time.perf_counter()
    with torch.no_grad():
        out_b = model(input_ids=prefix_b_ids, attention_mask=prefix_b_mask, use_cache=True, return_dict=True)
        
    cache_for_mamba = out_b.past_key_values
    
    N_a = phase1_snapshot["token_meta"]["prefix_tokens"]
    S = phase1_snapshot["token_meta"]["suffix_tokens"]
    N_b = prefix_b_ids.shape[1]
    
    src_layers = phase1_snapshot["cache_after_prefill"].get("layers", [])
    shift = N_b - N_a
    
    local_mask = prefix_b_mask
    with torch.no_grad():
        out_s = None
        for t in range(S):
            local_mask = torch.cat([local_mask, torch.ones((1, 1), dtype=local_mask.dtype, device=local_mask.device)], dim=1)
            out_s = model(
                input_ids=suffix_ids[:, t:t+1],
                attention_mask=local_mask,
                past_key_values=cache_for_mamba,
                use_cache=True,
                return_dict=True
            )
            cache_for_mamba = out_s.past_key_values
            
    for i in range(min(len(src_layers), len(getattr(cache_for_mamba, "layers", [])))):
        src = src_layers[i]
        dst = getattr(cache_for_mamba, "layers")[i]
        for k_name, v in src.items():
            if not torch.is_tensor(v):
                continue
            lk = k_name.lower()
            is_attn_k = any(name in lk for name in ["key", "k_cache", "keys"])
            is_attn_v = any(name in lk for name in ["value", "v_cache", "values"])
            
            if (is_attn_k or is_attn_v) and hasattr(dst, k_name):
                prefix_b_kv = getattr(dst, k_name)[:, :, :N_b, :]
                src_kv = v.to(device=device, dtype=model.dtype)
                suffix_kv = src_kv[:, :, N_a : N_a + S, :]
                if is_attn_k:
                    suffix_kv = mock_shift_rope(suffix_kv, shift)
                new_kv = torch.cat([prefix_b_kv, suffix_kv], dim=2)
                setattr(dst, k_name, new_kv)
    
    next_token = out_s.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    ttft_sec = time.perf_counter() - ttft_start
    
    t0 = time.perf_counter()
    text, toks, final_cache, gen_ppl = greedy_decode_with_cache_stats(
        model, tokenizer, cache_for_mamba, local_mask, next_token, max_new_tokens
    )
    decode_sec = time.perf_counter() - t0
    
    return {
        "scheme": "Scheme 1: KV Reuse",
        "ttft_sec": ttft_sec,
        "decode_sec": decode_sec,
        "gen_ppl": gen_ppl,
        "generated_text": text,
        "final_states": extract_mamba_state_tensors(final_cache),
    }

def apply_scheme_2(model, tokenizer, phase1_snapshot: Dict[str, Any], prefix_b_ids, prefix_b_mask, suffix_ids, suffix_mask, max_new_tokens, device):
    """
    Scheme 2: Zero-recompute grafting
    """
    ttft_start = time.perf_counter()
    with torch.no_grad():
        out_b = model(input_ids=prefix_b_ids, attention_mask=prefix_b_mask, use_cache=True, return_dict=True)
    
    cache = out_b.past_key_values
    
    N_a = phase1_snapshot["token_meta"]["prefix_tokens"]
    S = phase1_snapshot["token_meta"]["suffix_tokens"]
    N_b = prefix_b_ids.shape[1]
    
    src_layers = phase1_snapshot["cache_after_prefill"].get("layers", [])
    dst_layers = getattr(cache, "layers", [])
    shift = N_b - N_a
    
    for i in range(min(len(src_layers), len(dst_layers))):
        src = src_layers[i]
        dst = dst_layers[i]
        for k_name, v in src.items():
            if not torch.is_tensor(v):
                continue
            lk = k_name.lower()
            is_attn_k = any(name in lk for name in ["key", "k_cache", "keys"])
            is_attn_v = any(name in lk for name in ["value", "v_cache", "values"])
            is_mamba = ("recurrent" in lk) or ("conv" in lk) or ("ssm" in lk)
            
            if (is_attn_k or is_attn_v) and hasattr(dst, k_name):
                dst_kv = getattr(dst, k_name) 
                prefix_b_kv = dst_kv[:, :, :N_b, :]
                src_kv = v.to(device=device, dtype=model.dtype)
                suffix_kv = src_kv[:, :, N_a : N_a + S, :]
                if is_attn_k:
                    suffix_kv = mock_shift_rope(suffix_kv, shift)
                new_kv = torch.cat([prefix_b_kv, suffix_kv], dim=2)
                setattr(dst, k_name, new_kv)
                
            if is_mamba and hasattr(dst, k_name):
                setattr(dst, k_name, v.to(device=device, dtype=model.dtype))
                
    for i in range(min(len(src_layers), len(dst_layers))):
        dst = dst_layers[i]
        for k_name, v in src_layers[i].items():
            lk = k_name.lower()
            is_attn_k = any(name in lk for name in ["key", "k_cache", "keys"])
            is_attn_v = any(name in lk for name in ["value", "v_cache", "values"])
            if (is_attn_k or is_attn_v) and hasattr(dst, k_name):
                curr = getattr(dst, k_name)
                setattr(dst, k_name, curr[:, :, :-1, :])
                
    local_mask = torch.cat([prefix_b_mask, suffix_mask[:, :-1]], dim=1)
    
    with torch.no_grad():
        out = model(
            input_ids=suffix_ids[:, -1:],
            attention_mask=torch.cat([local_mask, torch.ones((1, 1), device=device, dtype=local_mask.dtype)], dim=1),
            past_key_values=cache,
            use_cache=True,
            return_dict=True
        )
        
    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    ttft_sec = time.perf_counter() - ttft_start
    final_cache = out.past_key_values
    
    actual_mask = torch.cat([prefix_b_mask, suffix_mask], dim=1)
    
    t0 = time.perf_counter()
    text, toks, end_cache, gen_ppl = greedy_decode_with_cache_stats(
        model, tokenizer, final_cache, actual_mask, next_token, max_new_tokens
    )
    decode_sec = time.perf_counter() - t0
    
    return {
        "scheme": "Scheme 2: Zero-recompute grafting",
        "ttft_sec": ttft_sec,
        "decode_sec": decode_sec,
        "gen_ppl": gen_ppl,
        "generated_text": text,
        "final_states": extract_mamba_state_tensors(end_cache),
    }

def main():
    parser = argparse.ArgumentParser(description="Zamba2 Suffix Benchmark 3.0")
    parser.add_argument("--model-id", type=str, default="Zyphra/Zamba2-1.2B-instruct")
    parser.add_argument("--prefix-a", type=str, default="The capital of France is Paris. ")
    parser.add_argument("--prefix-b", type=str, default="The capital of Spain is Madrid. ")
    parser.add_argument("--suffix", type=str, default="Wait, that's not right. The actual capital is " * 2)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    
    cfg = ExperimentConfig(
        model_id=args.model_id,
        device=args.device,
        dtype=args.dtype,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        trust_remote_code=True,
    )
    
    set_seed(args.seed)
    
    print(f"Loading {args.model_id}...")
    model, tokenizer = load_model_and_tokenizer(cfg)
    
    print("Running Phase 1 (Prefix A + Suffix) to get snapshot...")
    tok_a = tokenize_text(tokenizer, args.prefix_a, args.device)
    tok_s = tokenize_text(tokenizer, args.suffix, args.device)
    
    full_ids_a = torch.cat([tok_a["input_ids"], tok_s["input_ids"]], dim=1)
    full_mask_a = torch.cat([tok_a["attention_mask"], tok_s["attention_mask"]], dim=1)
    
    with torch.no_grad():
        out_a = model(input_ids=full_ids_a, attention_mask=full_mask_a, use_cache=True, return_dict=True)
    
    phase1_snapshot = {
        "cache_after_prefill": snapshot_cache(out_a.past_key_values),
        "token_meta": {
            "prefix_tokens": tok_a["input_ids"].shape[1],
            "suffix_tokens": tok_s["input_ids"].shape[1]
        }
    }
    
    tok_b = tokenize_text(tokenizer, args.prefix_b, args.device)
    
    print("\nRunning Scheme 0 (Baseline)...")
    res_0 = apply_scheme_0(
        model, tokenizer, tok_b["input_ids"], tok_b["attention_mask"], 
        tok_s["input_ids"], tok_s["attention_mask"], args.max_new_tokens, args.device
    )
    
    print("\nRunning Scheme 1 (KV Reuse)...")
    res_1 = apply_scheme_1(
        model, tokenizer, phase1_snapshot, tok_b["input_ids"], tok_b["attention_mask"], 
        tok_s["input_ids"], tok_s["attention_mask"], args.max_new_tokens, args.device
    )
    
    print("\nRunning Scheme 2 (Zero-recompute grafting)...")
    res_2 = apply_scheme_2(
        model, tokenizer, phase1_snapshot, tok_b["input_ids"], tok_b["attention_mask"], 
        tok_s["input_ids"], tok_s["attention_mask"], args.max_new_tokens, args.device
    )
    
    dist_1 = state_distance_summary(res_0["final_states"], res_1["final_states"])
    dist_2 = state_distance_summary(res_0["final_states"], res_2["final_states"])
    
    print("\n=== Benchmark Summary ===")
    print(f"Scheme 0 TTFT: {res_0['ttft_sec']:.4f}s  PPL: {res_0['gen_ppl']:.4f}  Text: {res_0['generated_text']}")
    print(f"Scheme 1 TTFT: {res_1['ttft_sec']:.4f}s  PPL: {res_1['gen_ppl']:.4f}  Text: {res_1['generated_text']}  (L2 dist to base: {dist_1['global_mean_l2']:.4f})")
    print(f"Scheme 2 TTFT: {res_2['ttft_sec']:.4f}s  PPL: {res_2['gen_ppl']:.4f}  Text: {res_2['generated_text']}  (L2 dist to base: {dist_2['global_mean_l2']:.4f})")

if __name__ == "__main__":
    main()
