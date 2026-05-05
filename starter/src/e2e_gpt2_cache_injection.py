import argparse
import os
import time
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoModelForCausalLM, AutoTokenizer

from hidden_cache_model import inject_hidden_cache_mechanism


@dataclass
class E2EConfig:
    model_id: str
    prompt: str
    batch_size: int
    decode_steps: int
    warmup_runs: int
    device: str
    dtype: torch.dtype
    tb_logdir: str
    precision: bool
    seed: int
    attn: str


def parse_dtype(dtype_name: str) -> torch.dtype:
    table = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype_name not in table:
        
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    return table[dtype_name]


def bytes_to_mb(num_bytes: int) -> float:
    return num_bytes / (1024.0 * 1024.0)


def nested_cache_nbytes(cache_obj: Any) -> int:
    if cache_obj is None:
        return 0
    if torch.is_tensor(cache_obj):
        return cache_obj.numel() * cache_obj.element_size()
    if isinstance(cache_obj, (list, tuple)):
        return sum(nested_cache_nbytes(x) for x in cache_obj)
    return 0


def prepare_model_and_tokenizer(cfg: E2EConfig) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        torch_dtype=cfg.dtype,
        attn_implementation=cfg.attn,
    )
    model.to(cfg.device)
    model.eval()

    if not cfg.precision:
        model = torch.compile(model)

    return model, tokenizer


def maybe_sync(device_type: str) -> None:
    if device_type == "cuda":
        torch.cuda.synchronize()


def get_model_context_window(model: AutoModelForCausalLM) -> Optional[int]:
    cfg = model.config
    if hasattr(cfg, "n_positions") and cfg.n_positions is not None:
        return int(cfg.n_positions)
    if hasattr(cfg, "max_position_embeddings") and cfg.max_position_embeddings is not None:
        return int(cfg.max_position_embeddings)
    return None


def trim_past_key_values(past_key_values: Any, max_past_len: int) -> Any:
    if past_key_values is None:
        return None
    if max_past_len <= 0:
        return None

    trimmed_layers = []
    for layer in past_key_values:
        # Baseline GPT-2 cache: (key, value)
        if isinstance(layer, tuple) and len(layer) == 2 and torch.is_tensor(layer[0]) and torch.is_tensor(layer[1]):
            key, value = layer
            if key.size(-2) > max_past_len:
                key = key[:, :, -max_past_len:, :]
                value = value[:, :, -max_past_len:, :]
            trimmed_layers.append((key, value))
            continue

        # Injected cache format: (hidden_cache,)
        if isinstance(layer, tuple) and len(layer) == 1 and torch.is_tensor(layer[0]):
            hidden_cache = layer[0]
            if hidden_cache.size(-2) > max_past_len:
                hidden_cache = hidden_cache[:, -max_past_len:, :]
            trimmed_layers.append((hidden_cache,))
            continue

        trimmed_layers.append(layer)

    return tuple(trimmed_layers)


def configure_reproducibility(cfg: E2EConfig) -> None:
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    if cfg.precision:
        torch.use_deterministic_algorithms(True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = False


def decode_one_step(
    model: AutoModelForCausalLM,
    token: torch.Tensor,
    attention_mask: torch.Tensor,
    past_key_values: Any,
    measure_time: bool,
    context_window: Optional[int],
) -> tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor, Optional[float]]:
    step_ms = None

    if context_window is not None:
        max_past_len = max(context_window - 1, 1)
        past_key_values = trim_past_key_values(past_key_values, max_past_len)

    attention_mask = torch.cat(
        [attention_mask, torch.ones((token.size(0), 1), device=token.device, dtype=attention_mask.dtype)],
        dim=1,
    )
    if context_window is not None and attention_mask.size(1) > context_window:
        attention_mask = attention_mask[:, -context_window:]

    if measure_time:
        maybe_sync(token.device.type)
        t0 = time.perf_counter()

    out = model(
        input_ids=token,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        use_cache=True,
    )

    if measure_time:
        maybe_sync(token.device.type)
        t1 = time.perf_counter()
        step_ms = (t1 - t0) * 1000.0

    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    return out.past_key_values, attention_mask, next_token, out.logits[:, -1, :], step_ms


def run_single_decode(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    cfg: E2EConfig,
    measure_step_times: bool,
    reset_peak_stats: bool,
    context_window: Optional[int],
) -> dict:
    with torch.no_grad():
        local_mask = attention_mask.clone()

        if cfg.device == "cuda" and reset_peak_stats:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        maybe_sync(input_ids.device.type)
        t0 = time.perf_counter()
        out = model(input_ids=input_ids, attention_mask=local_mask, use_cache=True)
        maybe_sync(input_ids.device.type)
        t1 = time.perf_counter()

        past_key_values = out.past_key_values
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated_tokens: list[torch.Tensor] = []

        decode_step_ms: list[float] = []
        if measure_step_times:
            for _ in range(cfg.decode_steps):
                past_key_values, local_mask, next_token, _, step_ms = decode_one_step(
                    model,
                    next_token,
                    local_mask,
                    past_key_values,
                    measure_time=True,
                    context_window=context_window,
                )
                decode_step_ms.append(float(step_ms))
                generated_tokens.append(next_token)
            decode_ms_per_token = sum(decode_step_ms) / len(decode_step_ms)
        else:
            maybe_sync(input_ids.device.type)
            d0 = time.perf_counter()
            for _ in range(cfg.decode_steps):
                past_key_values, local_mask, next_token, _, _ = decode_one_step(
                    model,
                    next_token,
                    local_mask,
                    past_key_values,
                    measure_time=False,
                    context_window=context_window,
                )
                generated_tokens.append(next_token)
            maybe_sync(input_ids.device.type)
            d1 = time.perf_counter()
            decode_ms_per_token = (d1 - d0) * 1000.0 / cfg.decode_steps

        if generated_tokens:
            generated_token_ids = torch.cat(generated_tokens, dim=1).detach().cpu()
        else:
            generated_token_ids = torch.empty((input_ids.size(0), 0), dtype=torch.long)

        peak_mb = bytes_to_mb(torch.cuda.max_memory_allocated()) if cfg.device == "cuda" else 0.0
        cache_mb = bytes_to_mb(nested_cache_nbytes(past_key_values))

    return {
        "prefill_ms": (t1 - t0) * 1000.0,
        "decode_ms_per_token": decode_ms_per_token,
        "decode_step_ms": decode_step_ms,
        "cache_mb": cache_mb,
        "cuda_peak_mb": peak_mb,
        "final_seq_len": int(local_mask.size(1)),
        "generated_token_ids": generated_token_ids,
    }


def run_decode_benchmark(model: AutoModelForCausalLM, tokenizer: AutoTokenizer, cfg: E2EConfig) -> dict:
    context_window = get_model_context_window(model)

    prompts = [cfg.prompt] * cfg.batch_size
    inputs = tokenizer(prompts, return_tensors="pt", padding=True)
    input_ids = inputs["input_ids"].to(cfg.device)
    attention_mask = inputs["attention_mask"].to(cfg.device)

    if context_window is not None and input_ids.size(1) > context_window:
        input_ids = input_ids[:, -context_window:]
        attention_mask = attention_mask[:, -context_window:]

    for _ in range(cfg.warmup_runs):
        _ = run_single_decode(
            model,
            input_ids,
            attention_mask,
            cfg,
            measure_step_times=False,
            reset_peak_stats=False,
            context_window=context_window,
        )

    return run_single_decode(
        model,
        input_ids,
        attention_mask,
        cfg,
        measure_step_times=True,
        reset_peak_stats=True,
        context_window=context_window,
    )


def kl_from_logits(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    # KL(P||Q), where P is baseline distribution.
    p = F.softmax(p_logits.float(), dim=-1)
    log_q = F.log_softmax(q_logits.float(), dim=-1)
    return float(F.kl_div(log_q, p, reduction="batchmean").item())


def compare_precision(
    baseline_model: AutoModelForCausalLM,
    injected_model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    cfg: E2EConfig,
) -> dict:
    context_window = get_model_context_window(baseline_model)

    prompts = [cfg.prompt] * cfg.batch_size
    inputs = tokenizer(prompts, return_tensors="pt", padding=True)
    input_ids = inputs["input_ids"].to(cfg.device)
    attention_mask_base = inputs["attention_mask"].to(cfg.device)
    attention_mask_inj = attention_mask_base.clone()

    if context_window is not None and input_ids.size(1) > context_window:
        input_ids = input_ids[:, -context_window:]
        attention_mask_base = attention_mask_base[:, -context_window:]
        attention_mask_inj = attention_mask_inj[:, -context_window:]

    with torch.no_grad():
        out_b = baseline_model(input_ids=input_ids, attention_mask=attention_mask_base, use_cache=True)
        out_i = injected_model(input_ids=input_ids, attention_mask=attention_mask_inj, use_cache=True)

        past_b = out_b.past_key_values
        past_i = out_i.past_key_values

        logits_b = out_b.logits[:, -1, :]
        logits_i = out_i.logits[:, -1, :]

        kl_steps: list[float] = [kl_from_logits(logits_b, logits_i)]

        next_token = logits_b.argmax(dim=-1, keepdim=True)

        for _ in range(cfg.decode_steps):
            past_b, attention_mask_base, next_token, logits_b, _ = decode_one_step(
                baseline_model,
                next_token,
                attention_mask_base,
                past_b,
                measure_time=False,
                context_window=context_window,
            )
            past_i, attention_mask_inj, _, logits_i, _ = decode_one_step(
                injected_model,
                next_token,
                attention_mask_inj,
                past_i,
                measure_time=False,
                context_window=context_window,
            )

            kl_steps.append(kl_from_logits(logits_b, logits_i))

    return {
        "kl_mean": float(sum(kl_steps) / len(kl_steps)),
        "kl_max": float(max(kl_steps)),
        "kl_steps": kl_steps,
    }


def pct_change(new_value: float, old_value: float) -> float:
    if old_value == 0:
        return float("nan")
    return (new_value - old_value) / old_value * 100.0


def print_comparison(baseline: dict, hidden: dict, replaced_layers: int, precision_result: Optional[dict]) -> None:
    print("=" * 88)
    print("E2E GPT-2 Decode Benchmark: Native KV Cache vs Injected Hidden-State Cache")
    print("=" * 88)
    print(f"Injected attention layers    : {replaced_layers}")
    print("-")
    print(f"Baseline prefill latency     : {baseline['prefill_ms']:.2f} ms")
    print(f"Injected prefill latency     : {hidden['prefill_ms']:.2f} ms")
    print("-")
    print(f"Baseline decode latency      : {baseline['decode_ms_per_token']:.4f} ms/token")
    print(f"Injected decode latency      : {hidden['decode_ms_per_token']:.4f} ms/token")
    print(
        f"Decode latency change        : {pct_change(hidden['decode_ms_per_token'], baseline['decode_ms_per_token']):.2f}%"
    )
    print("-")
    print(f"Baseline cache size estimate : {baseline['cache_mb']:.2f} MB")
    print(f"Injected cache size estimate : {hidden['cache_mb']:.2f} MB")
    print(f"Cache size change            : {pct_change(hidden['cache_mb'], baseline['cache_mb']):.2f}%")
    print("-")
    if precision_result is not None:
        print(f"KL divergence mean P||Q      : {precision_result['kl_mean']:.6e}")
        print(f"KL divergence max  P||Q      : {precision_result['kl_max']:.6e}")
    else:
        print("KL divergence                : skipped (enable --precision)")

    if baseline["cuda_peak_mb"] > 0.0 or hidden["cuda_peak_mb"] > 0.0:
        print("-")
        print(f"Baseline CUDA peak           : {baseline['cuda_peak_mb']:.2f} MB")
        print(f"Injected CUDA peak           : {hidden['cuda_peak_mb']:.2f} MB")
        print(f"CUDA peak change             : {pct_change(hidden['cuda_peak_mb'], baseline['cuda_peak_mb']):.2f}%")

    print("=" * 88)


def print_decoded_texts(tokenizer: AutoTokenizer, baseline: dict, hidden: dict) -> None:
    print("Decoded text samples (new tokens only):")
    print("-" * 88)
    baseline_texts = tokenizer.batch_decode(baseline["generated_token_ids"], skip_special_tokens=True)
    injected_texts = tokenizer.batch_decode(hidden["generated_token_ids"], skip_special_tokens=True)

    for idx, (base_text, inj_text) in enumerate(zip(baseline_texts, injected_texts)):
        is_same = base_text == inj_text
        print(f"[Compare ][sample {idx}] same={is_same}")
        if not is_same:
            diff_pos = 0
            max_common = min(len(base_text), len(inj_text))
            while diff_pos < max_common and base_text[diff_pos] == inj_text[diff_pos]:
                diff_pos += 1
            print(f"  first_diff_char_idx={diff_pos}")
        print(f"[Baseline][sample {idx}] {repr(base_text)[:80]}")
        print(f"[Injected][sample {idx}] {repr(inj_text)[:80]}")
    print("=" * 88)


def write_tensorboard(
    cfg: E2EConfig,
    baseline: dict,
    hidden: dict,
) -> None:
    if not cfg.tb_logdir:
        return

    model_slug = cfg.model_id.replace("/", "__")
    baseline_dir = os.path.join(cfg.tb_logdir, model_slug, "baseline")
    injected_dir = os.path.join(cfg.tb_logdir, model_slug, "injected")

    baseline_writer = SummaryWriter(log_dir=baseline_dir)
    injected_writer = SummaryWriter(log_dir=injected_dir)

    # Keep exactly the same scalar name in both runs for easy overlay in TensorBoard.
    scalar_name = "decode_step_ms"
    for step_idx, step_ms in enumerate(baseline["decode_step_ms"]):
        baseline_writer.add_scalar(scalar_name, step_ms, step_idx)
    for step_idx, step_ms in enumerate(hidden["decode_step_ms"]):
        injected_writer.add_scalar(scalar_name, step_ms, step_idx)

    baseline_writer.flush()
    baseline_writer.close()
    injected_writer.flush()
    injected_writer.close()


def parse_args() -> E2EConfig:
    parser = argparse.ArgumentParser(description="E2E GPT2 hidden-cache injection benchmark (API-aligned)")
    parser.add_argument("--model-id", type=str, default="openai-community/gpt2-xl")
    parser.add_argument("--prompt", type=str, default="Hidden cache can reduce memory footprint")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--tb-logdir", type=str, default="runs/hidden_cache_e2e")
    parser.add_argument("--precision", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attn", type=str, default="eager")
    args = parser.parse_args()

    if args.precision:
        # Precision mode is equivalent to --dtype=float32 + deterministic behavior.
        args.dtype = "float32"

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    if args.device == "cpu" and args.dtype == "float16":
        raise ValueError("float16 on CPU is not recommended for this benchmark; use float32 or bfloat16")

    return E2EConfig(
        model_id=args.model_id,
        prompt=args.prompt,
        batch_size=args.batch_size,
        decode_steps=args.decode_steps,
        warmup_runs=args.warmup_runs,
        device=args.device,
        dtype=parse_dtype(args.dtype),
        tb_logdir=args.tb_logdir,
        precision=args.precision,
        seed=args.seed,
        attn=args.attn,
    )


def main() -> None:
    cfg = parse_args()
    configure_reproducibility(cfg)

    baseline_model, tokenizer = prepare_model_and_tokenizer(cfg)
    injected_model, tokenizer_2 = prepare_model_and_tokenizer(cfg)
    replaced_layers = inject_hidden_cache_mechanism(injected_model)

    baseline_model.eval()
    injected_model.eval()

    baseline_result = run_decode_benchmark(baseline_model, tokenizer, cfg)
    hidden_result = run_decode_benchmark(injected_model, tokenizer_2, cfg)

    precision_result: Optional[dict] = None
    if cfg.precision:
        precision_result = compare_precision(baseline_model, injected_model, tokenizer_2, cfg)
        print_decoded_texts(tokenizer_2, baseline_result, hidden_result)

    print_comparison(baseline_result, hidden_result, replaced_layers, precision_result)
    write_tensorboard(cfg, baseline_result, hidden_result)


if __name__ == "__main__":
    main()
