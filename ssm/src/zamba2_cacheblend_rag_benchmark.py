import argparse
import json
import random
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm

from zamba2_suffix_cache_utils import (
    ExperimentConfig,
    load_model_and_tokenizer,
    rouge_l_f1,
    set_seed,
    tokenize_text,
    snapshot_cache,
)
from zamba2_phase3_variants import (
    _run_full,
    run_variant_a,
    run_variant_b,
    run_variant_c,
    run_variant_d,
)


def select_rag_samples(dataset, num_samples: int, min_len: int, max_len: int, seed: int):
    candidates = [item for item in dataset if min_len < len(item["input"]) < max_len]
    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates[:num_samples]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--min-input-len", type=int, default=200)
    parser.add_argument("--max-input-len", type=int, default=800)
    parser.add_argument("--dataset-seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--output", type=str, default="ssm/runs/zamba2_cacheblend_benchmark.json")
    args = parser.parse_args()

    cfg = ExperimentConfig(
        model_id="Zyphra/Zamba2-1.2B-instruct",
        device="cuda",
        dtype="bfloat16",
        seed=args.dataset_seed,
        max_new_tokens=args.max_new_tokens,
        trust_remote_code=False,
    )

    set_seed(cfg.seed)

    print("Loading Model...")
    model, tokenizer = load_model_and_tokenizer(cfg)

    print("Loading Dataset for RAG simulation...")
    ds = load_dataset("yahma/alpaca-cleaned")["train"]
    valid_samples = select_rag_samples(
        dataset=ds,
        num_samples=args.num_samples,
        min_len=args.min_input_len,
        max_len=args.max_input_len,
        seed=args.dataset_seed,
    )

    results = []

    for idx, sample in enumerate(tqdm(valid_samples, desc="Benchmarking CacheBlend-style RAG")):
        # CacheBlend RAG Scenario:
        # Precomputed Context: Document independently (Prefix_A is empty or just standard formatting)
        PREFIX_A = "Document Context:\n"
        SUFFIX = sample["input"] + "\n"
        
        # Serving Request: User asks a specific Question (Prefix_B), then append Document
        PREFIX_B = f"Answer the following question based on the document: {sample['instruction']}\n\nDocument Context:\n"

        # 1. Precompute Cache for Document (Standalone)
        tok_a = tokenize_text(tokenizer, PREFIX_A, cfg.device)
        tok_s = tokenize_text(tokenizer, SUFFIX, cfg.device)
        input_ids = torch.cat([tok_a["input_ids"], tok_s["input_ids"]], dim=1)
        mask = torch.cat([tok_a["attention_mask"], tok_s["attention_mask"]], dim=1)
        
        with torch.no_grad():
            out_phase1 = model(input_ids=input_ids, attention_mask=mask, use_cache=True, return_dict=True)
            
        phase1_snap = {
            "cache_after_prefill": snapshot_cache(out_phase1.past_key_values),
            "token_meta": {
                "prefix_tokens": tok_a["input_ids"].shape[1],
                "suffix_tokens": tok_s["input_ids"].shape[1],
                "total_tokens": input_ids.shape[1],
            }
        }

        # 2. Reference Pipeline (Full Prefill of Question + Document)
        ref = _run_full(model, tokenizer, PREFIX_B, SUFFIX, cfg.max_new_tokens, cfg.device)

        # 3. Variants (Testing Cache Reuse Strategies)
        res_a = run_variant_a(model, tokenizer, phase1_snap, PREFIX_B, SUFFIX, cfg.max_new_tokens, cfg.device, ref)
        res_b = run_variant_b(model, tokenizer, PREFIX_A, PREFIX_B, SUFFIX, cfg.max_new_tokens, cfg.device, ref)
        res_c = run_variant_c(model, tokenizer, phase1_snap, PREFIX_B, SUFFIX, 0.2, cfg.max_new_tokens, cfg.device, ref)
        res_d = run_variant_d(model, tokenizer, PREFIX_A, PREFIX_B, SUFFIX, cfg.max_new_tokens, cfg.device, ref)

        # CacheBlend Evaluation Metrics: TTFT Speedup, Quality Retention (ROUGE compared to Ref)
        metrics = {
            "sample": idx,
            "ref_ttft_sec": ref["ttft"],
            "ref_rouge": rouge_l_f1(ref["text"], sample["output"]),
            "variants": {}
        }

        for name, res in zip(["A_Recompute", "B_Linear", "C_Warmup", "D_Adapter"], [res_a, res_b, res_c, res_d]):
            metrics["variants"][name] = {
                "variant_ttft_sec": float(res["speed"]["ttft_sec"]),
                "ttft_speedup": float(res["speed"]["ttft_speedup_vs_ref"]),
                "decode_speedup_vs_ref": float(res["speed"]["decode_speedup_vs_ref"]),
                "rouge_vs_ground_truth": rouge_l_f1(res["generated_text"], sample["output"]),
                "quality_retention": float(res["quality"]["rouge_l_f1_vs_ref"]),
                "ppl_delta": float(res["quality"]["ppl_delta"]),
            }
        results.append(metrics)

    # Save
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
