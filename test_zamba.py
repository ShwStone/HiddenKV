import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
print("Loading tokenizer...", flush=True)
tokenizer = AutoTokenizer.from_pretrained("Zyphra/Zamba2-1.2B-instruct", trust_remote_code=False)
print("Loading model...", flush=True)
model = AutoModelForCausalLM.from_pretrained("Zyphra/Zamba2-1.2B-instruct", trust_remote_code=False, device_map="cuda", torch_dtype=torch.bfloat16)
print("Done!", flush=True)
