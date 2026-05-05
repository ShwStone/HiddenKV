import argparse
import math
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class BenchConfig:
    batch_size: int
    hidden_size: int
    num_heads: int
    prefill_len: int
    decode_steps: int
    warmup_steps: int
    device: str
    dtype: torch.dtype


def parse_dtype(name: str) -> torch.dtype:
    name = name.lower()
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[name]


def mb(num_bytes: int) -> float:
    return num_bytes / (1024.0 * 1024.0)


def tensor_nbytes(shape: tuple[int, ...], dtype: torch.dtype) -> int:
    elem_size = torch.tensor([], dtype=dtype).element_size()
    n = 1
    for x in shape:
        n *= x
    return n * elem_size


def shape_to_heads(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    b, t, d = x.shape
    head_dim = d // num_heads
    return x.view(b, t, num_heads, head_dim).transpose(1, 2).contiguous()


def attn_step(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # q: [B, H, 1, Dh], k/v: [B, H, T, Dh]
    dh = q.size(-1)
    scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(dh)
    probs = F.softmax(scores, dim=-1)
    out = torch.matmul(probs, v)
    return out


class BaselineKVCacheRunner:
    def __init__(self, hidden_size: int, num_heads: int, device: str, dtype: torch.dtype):
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.device = device
        self.dtype = dtype

        self.w_q = torch.randn(hidden_size, hidden_size, device=device, dtype=dtype)
        self.w_k = torch.randn(hidden_size, hidden_size, device=device, dtype=dtype)
        self.w_v = torch.randn(hidden_size, hidden_size, device=device, dtype=dtype)

    def reset(self) -> None:
        self.k_cache = None
        self.v_cache = None

    def prefill(self, hidden: torch.Tensor) -> None:
        k = hidden @ self.w_k
        v = hidden @ self.w_v
        self.k_cache = shape_to_heads(k, self.num_heads)
        self.v_cache = shape_to_heads(v, self.num_heads)

    def decode_step(self, hidden_t: torch.Tensor) -> torch.Tensor:
        q = hidden_t @ self.w_q
        k_new = hidden_t @ self.w_k
        v_new = hidden_t @ self.w_v

        q = shape_to_heads(q, self.num_heads)
        k_new = shape_to_heads(k_new, self.num_heads)
        v_new = shape_to_heads(v_new, self.num_heads)

        self.k_cache = torch.cat([self.k_cache, k_new], dim=2)
        self.v_cache = torch.cat([self.v_cache, v_new], dim=2)
        return attn_step(q, self.k_cache, self.v_cache)


class HiddenStateCacheRunner:
    def __init__(self, hidden_size: int, num_heads: int, device: str, dtype: torch.dtype):
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.device = device
        self.dtype = dtype

        self.w_q = torch.randn(hidden_size, hidden_size, device=device, dtype=dtype)
        self.w_k = torch.randn(hidden_size, hidden_size, device=device, dtype=dtype)
        self.w_v = torch.randn(hidden_size, hidden_size, device=device, dtype=dtype)

    def reset(self) -> None:
        self.h_cache = None

    def prefill(self, hidden: torch.Tensor) -> None:
        self.h_cache = hidden

    def decode_step(self, hidden_t: torch.Tensor) -> torch.Tensor:
        self.h_cache = torch.cat([self.h_cache, hidden_t], dim=1)

        q = hidden_t @ self.w_q
        # Recompute K/V from cached hidden states each step.
        k_all = self.h_cache @ self.w_k
        v_all = self.h_cache @ self.w_v

        q = shape_to_heads(q, self.num_heads)
        k_all = shape_to_heads(k_all, self.num_heads)
        v_all = shape_to_heads(v_all, self.num_heads)

        return attn_step(q, k_all, v_all)


def run_benchmark(cfg: BenchConfig, mode: str) -> dict:
    if cfg.hidden_size % cfg.num_heads != 0:
        raise ValueError("hidden_size must be divisible by num_heads")

    if mode == "kv":
        runner = BaselineKVCacheRunner(cfg.hidden_size, cfg.num_heads, cfg.device, cfg.dtype)
    elif mode == "hidden":
        runner = HiddenStateCacheRunner(cfg.hidden_size, cfg.num_heads, cfg.device, cfg.dtype)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    torch.manual_seed(0)
    prefill_hidden = torch.randn(
        cfg.batch_size,
        cfg.prefill_len,
        cfg.hidden_size,
        device=cfg.device,
        dtype=cfg.dtype,
    )

    decode_hidden = torch.randn(
        cfg.decode_steps + cfg.warmup_steps,
        cfg.batch_size,
        1,
        cfg.hidden_size,
        device=cfg.device,
        dtype=cfg.dtype,
    )

    runner.reset()
    runner.prefill(prefill_hidden)

    if cfg.device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    for i in range(cfg.warmup_steps):
        _ = runner.decode_step(decode_hidden[i])

    if cfg.device == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    for i in range(cfg.warmup_steps, cfg.warmup_steps + cfg.decode_steps):
        _ = runner.decode_step(decode_hidden[i])
    if cfg.device == "cuda":
        torch.cuda.synchronize()
    end = time.perf_counter()

    latency_ms_per_token = (end - start) * 1000.0 / cfg.decode_steps

    if cfg.device == "cuda":
        peak_bytes = torch.cuda.max_memory_allocated()
        current_bytes = torch.cuda.memory_allocated()
    else:
        peak_bytes = 0
        current_bytes = 0

    elem_size = torch.tensor([], dtype=cfg.dtype).element_size()
    total_len = cfg.prefill_len + cfg.warmup_steps + cfg.decode_steps
    cache_hidden_bytes = cfg.batch_size * total_len * cfg.hidden_size * elem_size
    cache_kv_bytes = 2 * cache_hidden_bytes

    cache_bytes = cache_kv_bytes if mode == "kv" else cache_hidden_bytes

    return {
        "mode": mode,
        "latency_ms_per_token": latency_ms_per_token,
        "cuda_peak_mb": mb(peak_bytes),
        "cuda_current_mb": mb(current_bytes),
        "cache_estimated_mb": mb(cache_bytes),
    }


def print_summary(kv_result: dict, hidden_result: dict) -> None:
    def pct_change(new_value: float, old_value: float) -> float:
        if old_value == 0:
            return float("nan")
        return (new_value - old_value) / old_value * 100.0

    mem_change = pct_change(hidden_result["cache_estimated_mb"], kv_result["cache_estimated_mb"])
    latency_change = pct_change(hidden_result["latency_ms_per_token"], kv_result["latency_ms_per_token"])

    print("=" * 80)
    print("Hidden-Cache vs KV-Cache Validation")
    print("=" * 80)
    print(f"KV cache estimated      : {kv_result['cache_estimated_mb']:.2f} MB")
    print(f"Hidden cache estimated  : {hidden_result['cache_estimated_mb']:.2f} MB")
    print(f"Estimated memory change : {mem_change:.2f}% (negative means reduced)")
    print("-")
    print(f"KV latency              : {kv_result['latency_ms_per_token']:.4f} ms/token")
    print(f"Hidden latency          : {hidden_result['latency_ms_per_token']:.4f} ms/token")
    print(f"Latency change          : {latency_change:.2f}% (positive means slower)")

    if kv_result["cuda_peak_mb"] > 0 or hidden_result["cuda_peak_mb"] > 0:
        peak_change = pct_change(hidden_result["cuda_peak_mb"], kv_result["cuda_peak_mb"])
        print("-")
        print(f"KV CUDA peak allocated  : {kv_result['cuda_peak_mb']:.2f} MB")
        print(f"Hidden CUDA peak alloc  : {hidden_result['cuda_peak_mb']:.2f} MB")
        print(f"CUDA peak memory change : {peak_change:.2f}%")

    print("=" * 80)


def parse_args() -> BenchConfig:
    parser = argparse.ArgumentParser(description="Benchmark KV cache vs hidden-state cache for MHA")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--prefill-len", type=int, default=1024)
    parser.add_argument("--decode-steps", type=int, default=128)
    parser.add_argument("--warmup-steps", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "bfloat16", "float32"],
    )

    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but CUDA is not available")

    return BenchConfig(
        batch_size=args.batch_size,
        hidden_size=args.hidden_size,
        num_heads=args.num_heads,
        prefill_len=args.prefill_len,
        decode_steps=args.decode_steps,
        warmup_steps=args.warmup_steps,
        device=args.device,
        dtype=parse_dtype(args.dtype),
    )


def main() -> None:
    cfg = parse_args()

    kv_result = run_benchmark(cfg, mode="kv")
    hidden_result = run_benchmark(cfg, mode="hidden")

    print_summary(kv_result, hidden_result)


if __name__ == "__main__":
    main()
