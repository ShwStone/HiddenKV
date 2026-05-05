"""Compare QA performance between Zamba2-1.2B and Qwen2.5-3B on the same samples."""
import torch
import random
import json
import gc
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
import sys
sys.path.insert(0, '/data/shwstone/Workspace/HiddenKV/CacheBlendSSM/src')
from dataset_utils import build_experiment_dataset, build_rag_input


def compute_f1(pred: str, gold: str) -> float:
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


def compute_f1_first5(pred: str, gold: str) -> float:
    pred_first = " ".join(pred.split()[:5])
    return compute_f1(pred_first, gold)


def answer_in_output(pred: str, gold: str) -> float:
    return 1.0 if gold.lower().strip() in pred.lower().strip() else 0.0


def evaluate_model(model_name: str, samples: list[dict], device: str = "cuda") -> list[dict]:
    """Evaluate a single model on the given text samples."""
    print(f"\n{'='*60}")
    print(f"Loading {model_name}...")
    print(f"{'='*60}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, trust_remote_code=True, torch_dtype=torch.float16
    ).to(device)
    model.eval()

    results = []
    for idx, sample in enumerate(samples):
        raw_input = build_rag_input(sample["chunks"], sample["question"], tokenizer=tokenizer)
        inputs = tokenizer(raw_input, return_tensors="pt").to(device)
        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        generated_ids = outputs[0][input_len:]
        eos_positions = (generated_ids == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
        if len(eos_positions) > 0:
            generated_ids = generated_ids[:eos_positions[0]]

        clean_output = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        gold = sample.get("answer", "")

        results.append({
            "idx": idx,
            "source": sample.get("source", "unknown"),
            "question": sample["question"],
            "gold": gold,
            "output": clean_output,
            "input_length": input_len,
            "f1": compute_f1(clean_output, gold),
            "f1_first5": compute_f1_first5(clean_output, gold),
            "contain": answer_in_output(clean_output, gold),
        })

        if idx < 5:
            print(f"\n[{idx}] {sample.get('source', '')}")
            print(f"  Q: {sample['question'][:80]}")
            print(f"  Gold: {gold}")
            print(f"  Out:  {clean_output[:100]}")
            print(f"  F1={results[-1]['f1']:.3f} Contain={results[-1]['contain']}")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def aggregate(results: list[dict]) -> dict:
    n = len(results)
    return {
        "n": n,
        "f1_mean": sum(r["f1"] for r in results) / n,
        "f1_first5_mean": sum(r["f1_first5"] for r in results) / n,
        "contain_rate": sum(r["contain"] for r in results) / n,
        "exact_match": sum(1.0 for r in results if r["output"].lower().strip() == r["gold"].lower().strip()) / n,
    }


def print_comparison(zamba_results: list[dict], qwen_results: list[dict]):
    z_agg = aggregate(zamba_results)
    q_agg = aggregate(qwen_results)

    print("\n" + "="*70)
    print("QA PERFORMANCE COMPARISON")
    print("="*70)
    print(f"{'Metric':<25} {'Zamba2-1.2B':>15} {'Qwen2.5-3B':>15} {'Delta':>10}")
    print("-"*70)

    metrics = [
        ("F1 (mean)", z_agg["f1_mean"], q_agg["f1_mean"]),
        ("F1-first5 (mean)", z_agg["f1_first5_mean"], q_agg["f1_first5_mean"]),
        ("Contain rate", z_agg["contain_rate"], q_agg["contain_rate"]),
        ("Exact match", z_agg["exact_match"], q_agg["exact_match"]),
    ]
    for name, z, q in metrics:
        print(f"{name:<25} {z:>15.4f} {q:>15.4f} {q-z:>+10.4f}")
    print("="*70)

    print("\n--- Per-Sample Breakdown ---")
    print(f"{'#':<4} {'Src':<10} {'Zamba F1':>10} {'Qwen F1':>10} {'Z Cont':>8} {'Q Cont':>8}")
    print("-"*60)
    for z, q in zip(zamba_results, qwen_results):
        print(f"{z['idx']:<4} {z['source']:<10} {z['f1']:>10.3f} {q['f1']:>10.3f} {z['contain']:>8.1f} {q['contain']:>8.1f}")


def main():
    NUM_SAMPLES = 100
    SEED = 42
    device = "cuda"

    random.seed(SEED)
    torch.manual_seed(SEED)

    # Build dataset once with a neutral tokenizer (Qwen's tokenizer)
    # The chunks are pure text, so both models will see the same content.
    print("Building dataset...")
    neutral_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", trust_remote_code=True)
    dataset = list(build_experiment_dataset(neutral_tok, num_samples=NUM_SAMPLES, seed=SEED))
    print(f"Built {len(dataset)} samples")

    zamba_results = evaluate_model("Zyphra/Zamba2-1.2B-instruct", dataset, device)
    qwen_results = evaluate_model("Qwen/Qwen2.5-3B-Instruct", dataset, device)

    print_comparison(zamba_results, qwen_results)

    out_dir = Path("/data/shwstone/Workspace/HiddenKV/CacheBlendSSM/runs/compare_qa")
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "zamba_results.json", "w") as f:
        json.dump(zamba_results, f, indent=2, ensure_ascii=False)
    with open(out_dir / "qwen_results.json", "w") as f:
        json.dump(qwen_results, f, indent=2, ensure_ascii=False)
    with open(out_dir / "summary.json", "w") as f:
        json.dump({
            "zamba": aggregate(zamba_results),
            "qwen": aggregate(qwen_results),
        }, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to {out_dir}")


if __name__ == "__main__":
    main()
