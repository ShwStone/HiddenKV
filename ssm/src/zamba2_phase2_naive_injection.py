import argparse
import time

import torch

from zamba2_suffix_cache_utils import (
    ExperimentConfig,
    LayerHookRecorder,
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
    state_distance_summary,
    tokenize_text,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2: 暴力状态注入与发散评估")
    parser.add_argument("--model-id", type=str, default="Zyphra/Zamba2-1.2B-instruct")
    parser.add_argument("--prefix-a", type=str, required=True)
    parser.add_argument("--prefix-b", type=str, required=True)
    parser.add_argument("--suffix", type=str, required=True)
    parser.add_argument("--phase1-cache", type=str, required=True)
    parser.add_argument("--phase1-metrics", type=str, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output-dir", type=str, default="ssm/runs/zamba2_suffix_blend/phase2")
    return parser.parse_args()


def _full_reference_pass(model, tokenizer, prefix_b: str, suffix: str, max_new_tokens: int, device: str):
    tok_b = tokenize_text(tokenizer, prefix_b, device)
    tok_s = tokenize_text(tokenizer, suffix, device)
    input_ids = torch.cat([tok_b["input_ids"], tok_s["input_ids"]], dim=1)
    attention_mask = torch.cat([tok_b["attention_mask"], tok_s["attention_mask"]], dim=1)

    ttft, next_token, cache_prefill = measure_ttft(model, input_ids, attention_mask)
    t0 = time.perf_counter()
    text, tokens, cache_final, gen_ppl = greedy_decode_with_cache_stats(
        model,
        tokenizer,
        cache_prefill,
        attention_mask,
        next_token,
        max_new_tokens=max_new_tokens,
    )
    decode_sec = time.perf_counter() - t0

    ppl = compute_perplexity(model, input_ids, attention_mask)
    states = extract_mamba_state_tensors(cache_final)

    return {
        "ttft": float(ttft),
        "decode_sec": float(decode_sec),
        "text": text,
        "tokens": tokens,
        "ppl": float(ppl),
        "gen_ppl": float(gen_ppl),
        "states": states,
    }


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
    set_seed(cfg.seed)
    out_dir = ensure_dir(args.output_dir)

    phase1_cache_obj = torch.load(args.phase1_cache, map_location="cpu")
    phase1_metrics = torch.load(args.phase1_metrics, map_location="cpu") if args.phase1_metrics.endswith(".pt") else None
    if phase1_metrics is None:
        import json

        with open(args.phase1_metrics, "r", encoding="utf-8") as f:
            phase1_metrics = json.load(f)

    baseline_text = str(phase1_metrics["quality"]["generated_text"])
    suffix_snapshot = phase1_cache_obj["cache_after_prefill"]

    model, tokenizer = load_model_and_tokenizer(cfg)
    recorder = LayerHookRecorder()
    recorder.register(model)

    # 参考真值：Prefix_B + Suffix 全量计算。
    ref = _full_reference_pass(model, tokenizer, args.prefix_b, args.suffix, cfg.max_new_tokens, cfg.device)

    # 注入路径：先仅 prefill Prefix_B，再粗暴覆盖为 Phase1 保存的 Suffix cache。
    tok_b = tokenize_text(tokenizer, args.prefix_b, cfg.device)
    with torch.no_grad():
        out_b = model(
            input_ids=tok_b["input_ids"],
            attention_mask=tok_b["attention_mask"],
            use_cache=True,
            return_dict=True,
        )

    cache_b = out_b.past_key_values
    restore_cache(
        cache_obj=cache_b,
        snapshot=suffix_snapshot,
        device=torch.device(cfg.device),
        dtype=model.dtype,
        include_attention=True,
        include_mamba=True,
    )

    # 跳过 Suffix prefill，直接继续生成。
    next_token = out_b.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    t0 = time.perf_counter()
    inj_text, inj_tokens, inj_final_cache, inj_gen_ppl = greedy_decode_with_cache_stats(
        model=model,
        tokenizer=tokenizer,
        past_key_values=cache_b,
        attention_mask=tok_b["attention_mask"],
        next_token=next_token,
        max_new_tokens=cfg.max_new_tokens,
    )
    inj_decode_sec = time.perf_counter() - t0

    inj_states = extract_mamba_state_tensors(inj_final_cache)
    divergence = state_distance_summary(ref["states"], inj_states)

    full_input = torch.cat([tok_b["input_ids"], tokenize_text(tokenizer, args.suffix, cfg.device)["input_ids"]], dim=1)
    full_mask = torch.ones_like(full_input, dtype=torch.long, device=full_input.device)
    inj_ppl = compute_perplexity(model, full_input, full_mask)

    rouge = rouge_l_f1(inj_text, ref["text"])
    f1 = simple_f1(inj_text, ref["text"])

    result = {
        "phase": "phase2_naive_injection",
        "config": config_to_dict(cfg),
        "inputs": {
            "prefix_a": args.prefix_a,
            "prefix_b": args.prefix_b,
            "suffix": args.suffix,
        },
        "reference_full": {
            "ttft_sec": ref["ttft"],
            "decode_sec": ref["decode_sec"],
            "perplexity": ref["ppl"],
            "generation_perplexity": ref["gen_ppl"],
            "generated_text": ref["text"],
            "generated_token_ids": ref["tokens"],
        },
        "naive_injection": {
            "decode_sec": float(inj_decode_sec),
            "perplexity": float(inj_ppl),
            "generation_perplexity": float(inj_gen_ppl),
            "generated_text": inj_text,
            "generated_token_ids": inj_tokens,
        },
        "divergence": divergence,
        "quality_degradation": {
            "ppl_delta": float(inj_ppl - ref["ppl"]),
            "generation_ppl_delta": float(inj_gen_ppl - ref["gen_ppl"]),
            "rouge_l_f1_vs_ref": float(rouge),
            "f1_vs_ref": float(f1),
            "rouge_l_f1_vs_phase1_baseline": float(rouge_l_f1(inj_text, baseline_text)),
            "f1_vs_phase1_baseline": float(simple_f1(inj_text, baseline_text)),
        },
        "speed": {
            "decode_speedup_vs_full": float(ref["decode_sec"] / max(inj_decode_sec, 1e-8)),
        },
        "hooks": recorder.to_dict(),
    }

    save_json(result, out_dir / "phase2_metrics.json")
    recorder.remove()
    print(f"[Phase2] done. metrics: {out_dir / 'phase2_metrics.json'}")


if __name__ == "__main__":
    main()
