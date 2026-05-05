import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers.models.zamba2.modeling_zamba2 import Zamba2Attention, Zamba2MambaMixer

from zamba2_suffix_cache_utils import ExperimentConfig, load_model_and_tokenizer, maybe_sync, set_seed, tokenize_text


class BlockTimer:
    def __init__(self, model: torch.nn.Module, device: str) -> None:
        self.model = model
        self.device = device
        self.enabled = False
        self.handles = []
        self.pending: dict[int, tuple[str, Any]] = {}
        self.pairs: dict[str, list[tuple[Any, Any]]] = defaultdict(list)
        self.cpu_start: dict[int, tuple[str, float]] = {}
        self.cpu_sec: dict[str, float] = defaultdict(float)

    def _bucket(self, module: torch.nn.Module) -> str | None:
        if isinstance(module, Zamba2MambaMixer):
            return "ssm"
        if isinstance(module, Zamba2Attention):
            return "attention"
        return None

    def _pre_hook(self, module: torch.nn.Module, inputs) -> None:
        if not self.enabled:
            return
        bucket = self._bucket(module)
        if bucket is None:
            return
        mid = id(module)
        if "cuda" in self.device and torch.cuda.is_available():
            start = torch.cuda.Event(enable_timing=True)
            start.record()
            self.pending[mid] = (bucket, start)
        else:
            self.cpu_start[mid] = (bucket, time.perf_counter())

    def _post_hook(self, module: torch.nn.Module, inputs, output) -> None:
        if not self.enabled:
            return
        bucket = self._bucket(module)
        if bucket is None:
            return
        mid = id(module)
        if "cuda" in self.device and torch.cuda.is_available():
            item = self.pending.pop(mid, None)
            if item is None:
                return
            _, start = item
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self.pairs[bucket].append((start, end))
        else:
            item = self.cpu_start.pop(mid, None)
            if item is None:
                return
            _, st = item
            self.cpu_sec[bucket] += max(0.0, time.perf_counter() - st)

    def install(self) -> None:
        for module in self.model.modules():
            if isinstance(module, (Zamba2Attention, Zamba2MambaMixer)):
                self.handles.append(module.register_forward_pre_hook(self._pre_hook))
                self.handles.append(module.register_forward_hook(self._post_hook))

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def reset(self) -> None:
        self.pending.clear()
        self.pairs.clear()
        self.cpu_start.clear()
        self.cpu_sec.clear()

    def summary_sec(self) -> dict[str, float]:
        out = {"ssm": 0.0, "attention": 0.0}
        if "cuda" in self.device and torch.cuda.is_available():
            torch.cuda.synchronize()
            for bucket in ["ssm", "attention"]:
                total_ms = 0.0
                for st, ed in self.pairs[bucket]:
                    total_ms += st.elapsed_time(ed)
                out[bucket] = total_ms / 1000.0
        else:
            out["ssm"] = float(self.cpu_sec.get("ssm", 0.0))
            out["attention"] = float(self.cpu_sec.get("attention", 0.0))
        return out

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def _select_samples(dataset, num_samples: int, min_len: int, max_len: int, seed: int):
    candidates = [item for item in dataset if min_len < len(item["input"]) < max_len]
    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates[:num_samples]


def _prefill_2048_block_profile(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    timer: BlockTimer,
) -> tuple[float, float, float]:
    maybe_sync(str(input_ids.device))
    t0 = time.perf_counter()
    timer.reset()
    timer.enable()

    with torch.no_grad():
        _ = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            return_dict=True,
        )

    timer.disable()
    maybe_sync(str(input_ids.device))
    prefill_sec = time.perf_counter() - t0
    block = timer.summary_sec()
    return float(prefill_sec), float(block["ssm"]), float(block["attention"])


def _mean(xs: list[float]) -> float:
    return sum(xs) / max(len(xs), 1)


def _std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile SSM vs Attention ratio during fast 2048-token prefill")
    parser.add_argument("--model-id", type=str, default="Zyphra/Zamba2-1.2B-instruct")
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--min-input-len", type=int, default=200)
    parser.add_argument("--max-input-len", type=int, default=800)
    parser.add_argument("--dataset-seed", type=int, default=2026)
    parser.add_argument("--prefill-len", type=int, default=2048)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--output", type=str, default="ssm/runs/zamba2_suffix_block_time_profile_seed2026_n10.json")
    args = parser.parse_args()

    set_seed(args.dataset_seed)
    cfg = ExperimentConfig(
        model_id=args.model_id,
        device=args.device,
        dtype=args.dtype,
        seed=args.dataset_seed,
        max_new_tokens=1,
        trust_remote_code=False,
    )

    print("[profile] loading model...")
    model, tokenizer = load_model_and_tokenizer(cfg)
    timer = BlockTimer(model, args.device)
    timer.install()

    print("[profile] loading dataset...")
    ds = load_dataset("yahma/alpaca-cleaned")["train"]
    samples = _select_samples(ds, args.num_samples, args.min_input_len, args.max_input_len, args.dataset_seed)

    rows = []
    for idx, sample in enumerate(tqdm(samples, desc="Suffix block time profile")):
        text = (
            "Answer the following question based on the document: "
            + sample["instruction"]
            + "\n\nDocument Context:\n"
            + sample["input"]
            + "\n"
            + sample["input"]
            + "\n"
            + sample["input"]
        )
        tok = tokenize_text(tokenizer, text, args.device)
        ids = tok["input_ids"]

        if ids.shape[1] < args.prefill_len:
            pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
            pad = torch.full(
                (ids.shape[0], args.prefill_len - ids.shape[1]),
                fill_value=int(pad_id),
                device=ids.device,
                dtype=ids.dtype,
            )
            prefill_ids = torch.cat([ids, pad], dim=1)
        else:
            prefill_ids = ids[:, : args.prefill_len]
        prefill_mask = torch.ones_like(prefill_ids)

        prefill_sec, ssm_sec, attn_sec = _prefill_2048_block_profile(
            model=model,
            input_ids=prefill_ids,
            attention_mask=prefill_mask,
            timer=timer,
        )

        other_sec = max(0.0, prefill_sec - ssm_sec - attn_sec)
        denom = max(ssm_sec + attn_sec, 1e-8)
        rows.append(
            {
                "sample": idx,
                "prefill_tokens": int(prefill_ids.shape[1]),
                "prefill_sec": prefill_sec,
                "ssm_sec": ssm_sec,
                "attention_sec": attn_sec,
                "other_sec": other_sec,
                "ssm_ratio_of_prefill": ssm_sec / max(prefill_sec, 1e-8),
                "attention_ratio_of_prefill": attn_sec / max(prefill_sec, 1e-8),
                "other_ratio_of_prefill": other_sec / max(prefill_sec, 1e-8),
                "ssm_ratio_within_ssm_attention": ssm_sec / denom,
                "attention_ratio_within_ssm_attention": attn_sec / denom,
            }
        )

    timer.remove()

    summary = {
        "num_samples": len(rows),
        "prefill_tokens": int(args.prefill_len),
        "prefill_sec_mean": _mean([r["prefill_sec"] for r in rows]),
        "ssm_sec_mean": _mean([r["ssm_sec"] for r in rows]),
        "attention_sec_mean": _mean([r["attention_sec"] for r in rows]),
        "ssm_ratio_of_prefill_mean": _mean([r["ssm_ratio_of_prefill"] for r in rows]),
        "attention_ratio_of_prefill_mean": _mean([r["attention_ratio_of_prefill"] for r in rows]),
        "other_ratio_of_prefill_mean": _mean([r["other_ratio_of_prefill"] for r in rows]),
        "ssm_ratio_within_ssm_attention_mean": _mean([r["ssm_ratio_within_ssm_attention"] for r in rows]),
        "attention_ratio_within_ssm_attention_mean": _mean([r["attention_ratio_within_ssm_attention"] for r in rows]),
        "ssm_ratio_of_prefill_std": _std([r["ssm_ratio_of_prefill"] for r in rows]),
        "attention_ratio_of_prefill_std": _std([r["attention_ratio_of_prefill"] for r in rows]),
    }

    payload = {
        "meta": {
            "model_id": args.model_id,
            "device": args.device,
            "dtype": args.dtype,
            "dataset": "yahma/alpaca-cleaned",
            "dataset_seed": args.dataset_seed,
            "min_input_len": args.min_input_len,
            "max_input_len": args.max_input_len,
            "prefill_len": args.prefill_len,
            "scenario": "single-shot fast prefill with fixed length context",
        },
        "summary": summary,
        "samples": rows,
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out), "summary": summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
