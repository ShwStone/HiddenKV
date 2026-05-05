import argparse
import time
from pathlib import Path

import torch

from zamba2_suffix_cache_utils import (
    ExperimentConfig,
    LayerHookRecorder,
    compute_perplexity,
    config_to_dict,
    ensure_dir,
    greedy_decode_with_cache,
    load_model_and_tokenizer,
    measure_ttft,
    save_json,
    set_seed,
    snapshot_cache,
    tokenize_text,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 1: Zamba2 状态提取与基线对齐")
    parser.add_argument("--model-id", type=str, default="Zyphra/Zamba2-1.2B-instruct")
    parser.add_argument("--prefix-a", type=str, required=True)
    parser.add_argument("--suffix", type=str, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output-dir", type=str, default="ssm/runs/zamba2_suffix_blend/phase1")
    return parser.parse_args()


def main() -> None:
    print("Starting Phase 1...", flush=True)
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

    print("Loading Model...", flush=True)
    model, tokenizer = load_model_and_tokenizer(cfg)
    recorder = LayerHookRecorder()
    recorder.register(model)

    print("Tokenizing...", flush=True)
    tok_prefix = tokenize_text(tokenizer, args.prefix_a, cfg.device)
    tok_suffix = tokenize_text(tokenizer, args.suffix, cfg.device)
    input_ids = torch.cat([tok_prefix["input_ids"], tok_suffix["input_ids"]], dim=1)
    attention_mask = torch.cat([tok_prefix["attention_mask"], tok_suffix["attention_mask"]], dim=1)

    # 记录基线 TTFT（prefill + first token）。
    ttft, next_token, cache_after_prefill = measure_ttft(model, input_ids, attention_mask)

    # 继续生成，输出基线文本。
    t0 = time.perf_counter()
    generated_text, generated_token_ids, final_cache = greedy_decode_with_cache(
        model=model,
        tokenizer=tokenizer,
        past_key_values=cache_after_prefill,
        attention_mask=attention_mask,
        next_token=next_token,
        max_new_tokens=cfg.max_new_tokens,
    )
    decode_time = time.perf_counter() - t0

    baseline_ppl = compute_perplexity(model, input_ids, attention_mask)

    result = {
        "phase": "phase1_baseline",
        "config": config_to_dict(cfg),
        "inputs": {
            "prefix_a": args.prefix_a,
            "suffix": args.suffix,
            "prefix_tokens": int(tok_prefix["input_ids"].shape[1]),
            "suffix_tokens": int(tok_suffix["input_ids"].shape[1]),
            "total_tokens": int(input_ids.shape[1]),
        },
        "timing": {
            "ttft_sec": float(ttft),
            "decode_sec": float(decode_time),
            "decode_tokens": int(len(generated_token_ids)),
            "decode_tokens_per_sec": float(len(generated_token_ids) / max(decode_time, 1e-8)),
        },
        "quality": {
            "perplexity": float(baseline_ppl),
            "generated_text": generated_text,
            "generated_token_ids": generated_token_ids,
        },
        "hooks": recorder.to_dict(),
    }

    save_json(result, out_dir / "phase1_metrics.json")

    # 保存 Suffix cache snapshot，为 Phase 2/3 提供注入源。
    snap = {
        "cache_after_prefill": snapshot_cache(cache_after_prefill),
        "cache_after_decode": snapshot_cache(final_cache),
        "token_meta": {
            "prefix_tokens": int(tok_prefix["input_ids"].shape[1]),
            "suffix_tokens": int(tok_suffix["input_ids"].shape[1]),
            "total_tokens": int(input_ids.shape[1]),
        },
    }
    torch.save(snap, out_dir / "phase1_cache_snapshot.pt")

    recorder.remove()
    print(f"[Phase1] done. metrics: {out_dir / 'phase1_metrics.json'}")


if __name__ == "__main__":
    main()
