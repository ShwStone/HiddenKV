import argparse
import json
import math
import os
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Optional

import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.zamba2.modeling_zamba2 import Zamba2MambaMixer


@dataclass
class ProbeConfig:
    model_id: str
    dataset_name: str
    dataset_split: str
    max_samples: int
    batch_size: int
    max_length: int
    decode_steps: int
    device: str
    dtype: torch.dtype
    seed: int
    trust_remote_code: bool
    output_dir: str
    rank_max_rows: int
    rank_max_cols: int
    max_metric_elems: int
    num_visualize_layers: int
    visualize_layer_ids: Optional[list[int]]


@dataclass
class MambaModuleInfo:
    name: str
    layer_idx: int
    class_name: str


class LayerStats:
    def __init__(self, name: str, layer_idx: int) -> None:
        self.name = name
        self.layer_idx = layer_idx
        self.shape_counter: Counter[str] = Counter()
        self.exponent_counter: Counter[int] = Counter()
        self.rank_values: list[int] = []
        self.calls = 0
        self.total_sampled_elems = 0

    def update(self, recurrent_states: torch.Tensor, cfg: ProbeConfig) -> None:
        # recurrent_states 是 Zamba2 DynamicCache 中的状态空间隐藏状态，语义上对应 KV cache 的可复用缓存变量。
        tensor = recurrent_states.detach()
        self.calls += 1
        self.shape_counter[str(tuple(tensor.shape))] += 1

        sampled = sample_flat_values(tensor, cfg.max_metric_elems)
        self.total_sampled_elems += int(sampled.numel())
        self.exponent_counter.update(exponent_histogram(sampled))

        matrix = matrix_for_rank(tensor, cfg.rank_max_rows, cfg.rank_max_cols)
        rank = int(torch.linalg.matrix_rank(matrix).item()) if matrix.numel() > 0 else 0
        self.rank_values.append(rank)

    def to_dict(self) -> dict[str, Any]:
        total_exp = sum(self.exponent_counter.values())
        distribution = []
        for exp, count in sorted(self.exponent_counter.items()):
            ratio = (count / total_exp) if total_exp > 0 else 0.0
            distribution.append({"exponent": int(exp), "count": int(count), "ratio": float(ratio)})

        entropy = 0.0
        if total_exp > 0:
            for item in distribution:
                p = item["ratio"]
                if p > 0:
                    entropy -= p * math.log2(p)

        rank_mean = float(sum(self.rank_values) / len(self.rank_values)) if self.rank_values else 0.0
        rank_max = int(max(self.rank_values)) if self.rank_values else 0
        rank_min = int(min(self.rank_values)) if self.rank_values else 0

        return {
            "layer_name": self.name,
            "layer_idx": self.layer_idx,
            "calls": self.calls,
            "observed_state_shapes": dict(self.shape_counter),
            "sampled_elements_total": self.total_sampled_elems,
            "exponent_entropy_bits": float(entropy),
            "exponent_distribution": distribution,
            "rank": {
                "mean": rank_mean,
                "min": rank_min,
                "max": rank_max,
                "values": self.rank_values,
            },
        }


def parse_dtype(name: str) -> torch.dtype:
    table = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = name.lower()
    if key not in table:
        raise ValueError(f"Unsupported dtype: {name}")
    return table[key]


def parse_layer_ids(raw: str) -> Optional[list[int]]:
    text = raw.strip()
    if text == "":
        return None
    values = []
    for piece in text.split(","):
        piece = piece.strip()
        if piece == "":
            continue
        values.append(int(piece))
    return sorted(set(values))


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_alpaca_prompt(example: dict[str, Any]) -> str:
    instruction = str(example.get("instruction", "")).strip()
    input_text = str(example.get("input", "")).strip()
    if input_text:
        return (
            "### Instruction:\n"
            f"{instruction}\n\n"
            "### Input:\n"
            f"{input_text}\n\n"
            "### Response:\n"
        )
    return (
        "### Instruction:\n"
        f"{instruction}\n\n"
        "### Response:\n"
    )


def sample_flat_values(tensor: torch.Tensor, max_elems: int) -> torch.Tensor:
    flat = tensor.detach().reshape(-1).contiguous()
    if flat.numel() <= max_elems:
        return flat
    step = math.ceil(flat.numel() / max_elems)
    return flat[::step][:max_elems]


def exponent_histogram(values: torch.Tensor) -> Counter[int]:
    values = values.detach().cpu().contiguous()
    if values.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        values = values.float()

    if values.dtype == torch.float16:
        bits = values.view(torch.uint16).to(torch.int32)
        exponents = ((bits >> 10) & 0x1F).reshape(-1)
    elif values.dtype == torch.bfloat16:
        bits = values.view(torch.uint16).to(torch.int32)
        exponents = ((bits >> 7) & 0xFF).reshape(-1)
    else:
        bits = values.view(torch.int32)
        exponents = ((bits & 0x7F800000) >> 23).reshape(-1)

    hist = torch.bincount(exponents)
    return Counter({int(i): int(c) for i, c in enumerate(hist.tolist()) if c > 0})


def matrix_for_rank(tensor: torch.Tensor, max_rows: int, max_cols: int) -> torch.Tensor:
    if tensor.ndim == 0:
        matrix = tensor.reshape(1, 1)
    elif tensor.ndim == 1:
        matrix = tensor.reshape(-1, 1)
    elif tensor.ndim == 2:
        matrix = tensor
    else:
        matrix = tensor.reshape(-1, tensor.shape[-1])

    if matrix.shape[0] > max_rows:
        step = math.ceil(matrix.shape[0] / max_rows)
        matrix = matrix[::step][:max_rows]
    if matrix.shape[1] > max_cols:
        step = math.ceil(matrix.shape[1] / max_cols)
        matrix = matrix[:, ::step][:, :max_cols]

    return matrix.detach().float().cpu()


def extract_layer_idx(name: str, module: torch.nn.Module) -> int:
    idx = getattr(module, "layer_idx", None)
    if isinstance(idx, int) and idx >= 0:
        return idx
    match = re.search(r"\.layers\.(\d+)\.", name)
    if match is not None:
        return int(match.group(1))
    return -1


def discover_mamba_mixers(model: torch.nn.Module) -> list[MambaModuleInfo]:
    modules: list[MambaModuleInfo] = []
    for name, module in model.named_modules():
        if name == "":
            continue

        is_exact = isinstance(module, Zamba2MambaMixer) or module.__class__.__name__ == "Zamba2MambaMixer"
        if not is_exact:
            continue

        modules.append(
            MambaModuleInfo(
                name=name,
                layer_idx=extract_layer_idx(name, module),
                class_name=module.__class__.__name__,
            )
        )

    modules.sort(key=lambda x: (x.layer_idx if x.layer_idx >= 0 else 10**9, x.name))
    return modules


def choose_visualized_modules(
    modules: list[MambaModuleInfo],
    num_visualize_layers: int,
    visualize_layer_ids: Optional[list[int]],
) -> list[MambaModuleInfo]:
    if visualize_layer_ids is not None:
        selected = [m for m in modules if m.layer_idx in visualize_layer_ids]
        if selected:
            return selected
    return modules[: max(0, num_visualize_layers)]


def get_cache_layer(cache_obj: Any, layer_idx: int) -> Optional[Any]:
    layers = getattr(cache_obj, "layers", None)
    if layers is None:
        return None
    if not isinstance(layer_idx, int) or layer_idx < 0 or layer_idx >= len(layers):
        return None
    return layers[layer_idx]


def collect_recurrent_states_from_cache(
    cache_obj: Any,
    modules: list[MambaModuleInfo],
    stats: dict[str, LayerStats],
    cfg: ProbeConfig,
) -> int:
    collected = 0
    for info in modules:
        layer = get_cache_layer(cache_obj, info.layer_idx)
        if layer is None:
            continue
        recurrent_states = getattr(layer, "recurrent_states", None)
        if recurrent_states is None or not torch.is_tensor(recurrent_states):
            continue
        if not recurrent_states.dtype.is_floating_point:
            continue
        stats[info.name].update(recurrent_states, cfg)
        collected += 1
    return collected


def run_probe(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    cfg: ProbeConfig,
    modules: list[MambaModuleInfo],
) -> dict[str, Any]:
    dataset = load_dataset(cfg.dataset_name, split=cfg.dataset_split)
    if cfg.max_samples > 0:
        dataset = dataset.select(range(min(cfg.max_samples, len(dataset))))

    prompts = [build_alpaca_prompt(row) for row in dataset]

    layer_stats = {m.name: LayerStats(name=m.name, layer_idx=m.layer_idx) for m in modules}
    processed = 0
    collected_state_snapshots = 0

    for start in tqdm(range(0, len(prompts), cfg.batch_size), desc="SSM cache-state probe"):
        batch_prompts = prompts[start : start + cfg.batch_size]
        if not batch_prompts:
            continue

        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=cfg.max_length,
        )
        input_ids = inputs["input_ids"].to(cfg.device)
        attention_mask = inputs["attention_mask"].to(cfg.device)

        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True,
                return_dict=True,
            )

        cache_obj = outputs.past_key_values
        collected_state_snapshots += collect_recurrent_states_from_cache(cache_obj, modules, layer_stats, cfg)

        # 继续 decode 若干步，采样动态更新后的缓存状态。
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        past_key_values = outputs.past_key_values
        local_mask = attention_mask

        for _ in range(cfg.decode_steps):
            local_mask = torch.cat(
                [
                    local_mask,
                    torch.ones((local_mask.size(0), 1), device=local_mask.device, dtype=local_mask.dtype),
                ],
                dim=1,
            )
            with torch.no_grad():
                outputs = model(
                    input_ids=next_token,
                    attention_mask=local_mask,
                    past_key_values=past_key_values,
                    use_cache=True,
                    return_dict=True,
                )

            past_key_values = outputs.past_key_values
            next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            collected_state_snapshots += collect_recurrent_states_from_cache(past_key_values, modules, layer_stats, cfg)

        processed += int(input_ids.size(0))

    return {
        "processed_samples": processed,
        "collected_state_snapshots": collected_state_snapshots,
        "state_type": "DynamicCache.layers[layer_idx].recurrent_states",
        "layers": {name: stat.to_dict() for name, stat in layer_stats.items()},
    }


def plot_layer_stats(layer_dict: dict[str, Any], output_dir: str) -> list[str]:
    paths: list[str] = []
    safe_name = layer_dict["layer_name"].replace(".", "_")

    exps = [item["exponent"] for item in layer_dict["exponent_distribution"]]
    ratios = [item["ratio"] for item in layer_dict["exponent_distribution"]]
    if exps:
        fig = plt.figure(figsize=(8, 4))
        ax = fig.add_subplot(111)
        ax.bar(exps, ratios, width=0.9)
        ax.set_title(f"Exponent Distribution - {layer_dict['layer_name']}")
        ax.set_xlabel("Exponent Bucket")
        ax.set_ylabel("Ratio")
        fig.tight_layout()
        exp_path = os.path.join(output_dir, f"{safe_name}_exp_distribution.png")
        fig.savefig(exp_path, dpi=160)
        plt.close(fig)
        paths.append(exp_path)

    ranks = layer_dict["rank"]["values"]
    if ranks:
        fig = plt.figure(figsize=(8, 4))
        ax = fig.add_subplot(111)
        ax.plot(list(range(len(ranks))), ranks, marker="o", linewidth=1.5)
        ax.set_title(f"Rank by Snapshot - {layer_dict['layer_name']}")
        ax.set_xlabel("Snapshot Index")
        ax.set_ylabel("Matrix Rank")
        fig.tight_layout()
        rank_path = os.path.join(output_dir, f"{safe_name}_rank_curve.png")
        fig.savefig(rank_path, dpi=160)
        plt.close(fig)
        paths.append(rank_path)

    return paths


def prepare_model_and_tokenizer(cfg: ProbeConfig) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, trust_remote_code=cfg.trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        trust_remote_code=cfg.trust_remote_code,
        torch_dtype=cfg.dtype,
    )
    model.to(cfg.device)
    model.eval()
    return model, tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze compressibility of Zamba2 SSM cache states.")
    parser.add_argument("--model-id", type=str, default="Zyphra/Zamba2-1.2B-instruct")
    parser.add_argument("--dataset-name", type=str, default="yahma/alpaca-cleaned")
    parser.add_argument("--dataset-split", type=str, default="train")
    parser.add_argument("--max-samples", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--decode-steps", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-remote-code", action="store_true", default=True)
    parser.add_argument("--no-trust-remote-code", action="store_false", dest="trust_remote_code")
    parser.add_argument("--output-dir", type=str, default="ssm/runs/zamba2_mamba_hiddenstates")
    parser.add_argument("--rank-max-rows", type=int, default=512)
    parser.add_argument("--rank-max-cols", type=int, default=512)
    parser.add_argument("--max-metric-elems", type=int, default=200000)
    parser.add_argument("--num-visualize-layers", type=int, default=4)
    parser.add_argument("--visualize-layer-ids", type=str, default="")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> ProbeConfig:
    return ProbeConfig(
        model_id=args.model_id,
        dataset_name=args.dataset_name,
        dataset_split=args.dataset_split,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        max_length=args.max_length,
        decode_steps=args.decode_steps,
        device=args.device,
        dtype=parse_dtype(args.dtype),
        seed=args.seed,
        trust_remote_code=args.trust_remote_code,
        output_dir=args.output_dir,
        rank_max_rows=args.rank_max_rows,
        rank_max_cols=args.rank_max_cols,
        max_metric_elems=args.max_metric_elems,
        num_visualize_layers=args.num_visualize_layers,
        visualize_layer_ids=parse_layer_ids(args.visualize_layer_ids),
    )


def main() -> None:
    cfg = build_config(parse_args())
    set_seed(cfg.seed)
    os.makedirs(cfg.output_dir, exist_ok=True)

    model, tokenizer = prepare_model_and_tokenizer(cfg)
    mamba_modules = discover_mamba_mixers(model)
    if not mamba_modules:
        raise RuntimeError("No Zamba2MambaMixer modules found. Check model loading and trust_remote_code.")

    result = run_probe(model, tokenizer, cfg, mamba_modules)

    visual_modules = choose_visualized_modules(
        modules=mamba_modules,
        num_visualize_layers=cfg.num_visualize_layers,
        visualize_layer_ids=cfg.visualize_layer_ids,
    )

    figure_paths: list[str] = []
    for m in visual_modules:
        figure_paths.extend(plot_layer_stats(result["layers"][m.name], cfg.output_dir))

    serializable_cfg = asdict(cfg)
    serializable_cfg["dtype"] = str(cfg.dtype).replace("torch.", "")

    payload = {
        "config": serializable_cfg,
        "mamba_modules": [asdict(m) for m in mamba_modules],
        "visualized_modules": [asdict(m) for m in visual_modules],
        "figures": figure_paths,
        "result": result,
    }

    output_json = os.path.join(cfg.output_dir, "zamba2_mamba_hiddenstates_compressibility.json")
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    shape_preview = {
        name: layer["observed_state_shapes"]
        for name, layer in result["layers"].items()
    }

    print(
        json.dumps(
            {
                "output_json": output_json,
                "processed_samples": result["processed_samples"],
                "collected_state_snapshots": result["collected_state_snapshots"],
                "num_mamba_mixers": len(mamba_modules),
                "state_type": result["state_type"],
                "state_shapes": shape_preview,
                "figure_count": len(figure_paths),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
