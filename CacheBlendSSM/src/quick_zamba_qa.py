"""Quick QA quality check for Zamba2-1.2B-Instruct with raw I/O."""
import torch
import random
import json
from transformers import AutoTokenizer, AutoModelForCausalLM
import sys
sys.path.insert(0, '/data/shwstone/Workspace/HiddenKV/CacheBlendSSM/src')
from dataset_utils import build_experiment_dataset, build_rag_input

random.seed(42)
torch.manual_seed(42)

device = "cuda"
model_name = "Zyphra/Zamba2-1.2B-instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name, trust_remote_code=True, torch_dtype=torch.float16
).to(device)
model.eval()

dataset = build_experiment_dataset(tokenizer, num_samples=10, seed=42)
samples = [item for item in dataset]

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
    # stop at eos
    eos_positions = (generated_ids == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
    if len(eos_positions) > 0:
        generated_ids = generated_ids[:eos_positions[0]]

    raw_output = tokenizer.decode(generated_ids, skip_special_tokens=False)
    clean_output = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    results.append({
        "idx": idx,
        "source": sample.get("source", "unknown"),
        "question": sample["question"],
        "gold": sample["answer"],
        "raw_input": raw_input,
        "raw_output": raw_output,
        "clean_output": clean_output,
        "input_length": input_len,
    })
    print(f"\n--- Sample {idx} ({sample.get('source','')}) ---")
    print(f"Q: {sample['question']}")
    print(f"Gold: {sample['answer']}")
    print(f"RawOut: {repr(raw_output)}")
    print(f"Clean: {clean_output}")

with open("/data/shwstone/Workspace/HiddenKV/CacheBlendSSM/runs/zamba_quick_qa.json", "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
