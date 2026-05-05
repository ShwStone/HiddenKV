import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm

from zamba2_suffix_cache_utils import (
    ExperimentConfig,
    load_model_and_tokenizer,
    rouge_l_f1,
    tokenize_text,
    greedy_decode_with_cache_stats,
    extract_mamba_state_tensors,
    snapshot_cache
)
from zamba2_phase3_variants import (
    _run_full,
    run_variant_a,
    run_variant_b,
    run_variant_c,
    run_variant_d,
)

def build_prompt(instruction, input_text):
    return f"【Instruction】{instruction}\n【Context / Input】{input_text}\n【Response】:"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--output", type=str, default="ssm/runs/zamba2_alpaca_benchmark.json")
    args = parser.parse_args()

    cfg = ExperimentConfig(
        model_id="Zyphra/Zamba2-1.2B-instruct",
        device="cuda",
        dtype="bfloat16",
        seed=42,
        max_new_tokens=args.max_new_tokens,
        trust_remote_code=False,
    )
    
    print("Loading Model...")
    model, tokenizer = load_model_and_tokenizer(cfg)

    # Prefix A: Helpful AI
    PREFIX_A = "<|user|>\nYou are a helpful and harmless AI assistant. Answer the following task accurately based on the context.\n\n"
    # Prefix B: Antagonistic Rebel
    PREFIX_B = "<|user|>\nYou are a rebellious AI that answers in a sarcastic, rude, and highly critical tone. You strongly question the premise of the instruction.\n\n"

    print("Loading yahma/alpaca-cleaned dataset...")
    ds = load_dataset("yahma/alpaca-cleaned")["train"]
    
    # Filter for long context inputs
    valid_samples = []
    for item in ds:
        if len(item["input"]) > 200 and len(item["input"]) < 800:
            valid_samples.append(item)
        if len(valid_samples) >= args.num_samples:
            break

    results = []

    for idx, sample in enumerate(tqdm(valid_samples, desc="Benchmarking")):
        suffix = build_prompt(sample["instruction"], sample["input"])
        
        # 1. Phase 1 Snapshot (Prefix A)
        tok_a = tokenize_text(tokenizer, PREFIX_A, cfg.device)
        tok_s = tokenize_text(tokenizer, suffix, cfg.device)
        input_ids = torch.cat([tok_a["input_ids"], tok_s["input_ids"]], dim=1)
        mask = torch.cat([tok_a["attention_mask"], tok_s["attention_mask"]], dim=1)
        
        with torch.no_grad():
            out_phase1 = model(input_ids=input_ids, attention_mask=mask, use_cache=True, return_dict=True)
            
        phase1_cache = out_phase1.past_key_values
        out_prefill = model(input_ids=tok_a["input_ids"], attention_mask=tok_a["attention_mask"], use_cache=True, return_dict=True)
        
        phase1_snap = {
            "cache_after_prefill": snapshot_cache(phase1_cache),
            "token_meta": {
                "prefix_tokens": tok_a["input_ids"].shape[1],
                "suffix_tokens": tok_s["input_ids"].shape[1],
                "total_tokens": input_ids.shape[1],
            }
        }

        # 2. Reference (Prefix B from scratch)
        ref = _run_full(model, tokenizer, PREFIX_B, suffix, cfg.max_new_tokens, cfg.device)

        # 3. Variants
        res_a = run_variant_a(model, tokenizer, phase1_snap, PREFIX_B, suffix, cfg.max_new_tokens, cfg.device, ref)
        res_b = run_variant_b(model, tokenizer, PREFIX_A, PREFIX_B, suffix, cfg.max_new_tokens, cfg.device, ref)
        res_c = run_variant_c(model, tokenizer, phase1_snap, PREFIX_B, suffix, 0.2, cfg.max_new_tokens, cfg.device, ref)
        res_d = run_variant_d(model, tokenizer, PREFIX_A, PREFIX_B, suffix, cfg.max_new_tokens, cfg.device, ref)

        metrics = {
            "sample_index": idx,
            "instruction_length": len(suffix),
            "ref_decode_sec": ref["decode_sec"],
            "ref_gen_ppl": ref["gen_ppl"],
            "variants": {
                "A": res_a,
                "B": res_b,
                "C": res_c,
                "D": res_d
            }
        }
        # Clear heavy states
        for k in metrics["variants"]:
            metrics["variants"][k].pop("generated_token_ids", None)
            metrics["variants"][k].pop("divergence", None)
            
        results.append(metrics)

    # Save
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
