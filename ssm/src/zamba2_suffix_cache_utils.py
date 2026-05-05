import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.zamba2.modeling_zamba2 import Zamba2Attention, Zamba2MambaMixer


@dataclass
class ExperimentConfig:
    model_id: str
    device: str
    dtype: str
    seed: int
    max_new_tokens: int
    trust_remote_code: bool


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(data: dict[str, Any], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def load_model_and_tokenizer(cfg: ExperimentConfig):
    dtype = parse_dtype(cfg.dtype)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, trust_remote_code=cfg.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        torch_dtype=dtype,
        trust_remote_code=cfg.trust_remote_code,
        device_map=None,
    )
    model.to(cfg.device)
    model.eval()
    return model, tokenizer


def tokenize_text(tokenizer, text: str, device: str) -> dict[str, torch.Tensor]:
    batch = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    return {k: v.to(device) for k, v in batch.items()}


def concat_tokenized(prefix: dict[str, torch.Tensor], suffix: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    input_ids = torch.cat([prefix["input_ids"], suffix["input_ids"]], dim=1)
    attention_mask = torch.cat([prefix["attention_mask"], suffix["attention_mask"]], dim=1)
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def maybe_sync(device: str) -> None:
    if "cuda" in device and torch.cuda.is_available():
        torch.cuda.synchronize()


def measure_ttft(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> tuple[float, torch.Tensor, Any]:
    maybe_sync(str(input_ids.device))
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True, return_dict=True)
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    maybe_sync(str(input_ids.device))
    ttft = time.perf_counter() - t0
    return ttft, next_token, out.past_key_values


def greedy_decode_with_cache(
    model,
    tokenizer,
    past_key_values,
    attention_mask: torch.Tensor,
    next_token: torch.Tensor,
    max_new_tokens: int,
) -> tuple[str, list[int], Any]:
    generated: list[int] = []
    cache = past_key_values
    local_mask = attention_mask
    token = next_token

    with torch.no_grad():
        for _ in range(max_new_tokens):
            local_mask = torch.cat(
                [
                    local_mask,
                    torch.ones((local_mask.size(0), 1), device=local_mask.device, dtype=local_mask.dtype),
                ],
                dim=1,
            )
            out = model(
                input_ids=token,
                attention_mask=local_mask,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
            cache = out.past_key_values
            token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated.append(int(token[0, 0].item()))

    text = tokenizer.decode(generated, skip_special_tokens=True)
    return text, generated, cache


def greedy_decode_with_cache_stats(
    model,
    tokenizer,
    past_key_values,
    attention_mask: torch.Tensor,
    next_token: torch.Tensor,
    max_new_tokens: int,
) -> tuple[str, list[int], Any, float]:
    """Greedy decode and return generation-path perplexity on selected tokens.

    The perplexity here is computed from the logits that actually produced each generated token,
    so it is sensitive to cache/state manipulation strategies.
    """
    generated: list[int] = []
    cache = past_key_values
    local_mask = attention_mask
    token = next_token
    nll_sum = 0.0

    with torch.no_grad():
        for _ in range(max_new_tokens):
            local_mask = torch.cat(
                [
                    local_mask,
                    torch.ones((local_mask.size(0), 1), device=local_mask.device, dtype=local_mask.dtype),
                ],
                dim=1,
            )
            out = model(
                input_ids=token,
                attention_mask=local_mask,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
            cache = out.past_key_values
            logits = out.logits[:, -1, :]
            token = logits.argmax(dim=-1, keepdim=True)
            log_probs = F.log_softmax(logits, dim=-1)
            picked = log_probs.gather(dim=-1, index=token).squeeze(-1)
            nll_sum += float((-picked).mean().item())
            generated.append(int(token[0, 0].item()))

    text = tokenizer.decode(generated, skip_special_tokens=True)
    mean_nll = nll_sum / max(len(generated), 1)
    gen_ppl = float(math.exp(min(mean_nll, 50.0)))
    return text, generated, cache, gen_ppl


def compute_perplexity(model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> float:
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids, return_dict=True)
    loss = float(out.loss.item())
    return float(math.exp(min(loss, 50.0)))


def _clone_tensor(x: torch.Tensor) -> torch.Tensor:
    return x.detach().clone().cpu()


def _clone_obj(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return _clone_tensor(obj)
    if isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    if isinstance(obj, dict):
        return {k: _clone_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        cloned = [_clone_obj(v) for v in obj]
        return tuple(cloned) if isinstance(obj, tuple) else cloned
    return copy.deepcopy(obj)


def snapshot_cache(cache_obj: Any) -> dict[str, Any]:
    if cache_obj is None:
        return {"meta": {}, "layers": []}

    meta: dict[str, Any] = {}
    layers = getattr(cache_obj, "layers", None)

    for k, v in vars(cache_obj).items():
        if k == "layers":
            continue
        meta[k] = _clone_obj(v)

    layer_snaps: list[dict[str, Any]] = []
    if layers is not None:
        for layer in layers:
            snap: dict[str, Any] = {}
            for k, v in vars(layer).items():
                snap[k] = _clone_obj(v)
            layer_snaps.append(snap)

    return {"meta": meta, "layers": layer_snaps}


def _to_device_obj(obj: Any, device: torch.device, dtype: Optional[torch.dtype] = None) -> Any:
    if torch.is_tensor(obj):
        if dtype is not None and obj.dtype.is_floating_point:
            return obj.to(device=device, dtype=dtype)
        return obj.to(device=device)
    if isinstance(obj, dict):
        return {k: _to_device_obj(v, device, dtype) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_device_obj(v, device, dtype) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_device_obj(v, device, dtype) for v in obj)
    return obj


def restore_cache(
    cache_obj: Any,
    snapshot: dict[str, Any],
    device: torch.device,
    dtype: Optional[torch.dtype],
    include_attention: bool = True,
    include_mamba: bool = True,
) -> None:
    if cache_obj is None:
        return

    for k, v in snapshot.get("meta", {}).items():
        setattr(cache_obj, k, _to_device_obj(v, device, dtype))

    src_layers = snapshot.get("layers", [])
    dst_layers = getattr(cache_obj, "layers", [])
    n = min(len(src_layers), len(dst_layers))
    for i in range(n):
        src = src_layers[i]
        dst = dst_layers[i]
        for k, v in src.items():
            lk = k.lower()
            is_mamba_attr = ("recurrent" in lk) or ("conv" in lk) or ("ssm" in lk)
            is_attn_attr = any(name in lk for name in ["key", "value", "k_cache", "v_cache", "keys", "values"])

            if is_mamba_attr and not include_mamba:
                continue
            if is_attn_attr and not include_attention:
                continue
            if (not is_mamba_attr) and (not is_attn_attr):
                continue

            setattr(dst, k, _to_device_obj(v, device, dtype))


def extract_mamba_state_tensors(cache_obj: Any) -> dict[int, torch.Tensor]:
    layers = getattr(cache_obj, "layers", [])
    out: dict[int, torch.Tensor] = {}
    for i, layer in enumerate(layers):
        state = getattr(layer, "recurrent_states", None)
        if torch.is_tensor(state):
            out[i] = state.detach().clone().float().cpu()
    return out


def state_distance_summary(
    ref: dict[int, torch.Tensor],
    test: dict[int, torch.Tensor],
) -> dict[str, Any]:
    per_layer = {}
    l2_vals = []
    cos_vals = []
    for layer_idx, ref_tensor in ref.items():
        if layer_idx not in test:
            continue
        t = test[layer_idx]
        if ref_tensor.numel() == 0 or t.numel() == 0:
            continue
        a = ref_tensor.reshape(-1)
        b = t.reshape(-1)
        n = min(a.numel(), b.numel())
        a = a[:n]
        b = b[:n]
        l2 = torch.norm(a - b, p=2).item()
        cos = F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0), dim=1).item()
        per_layer[str(layer_idx)] = {"l2": float(l2), "cosine": float(cos)}
        l2_vals.append(l2)
        cos_vals.append(cos)

    return {
        "per_layer": per_layer,
        "global_mean_l2": float(np.mean(l2_vals)) if l2_vals else None,
        "global_mean_cosine": float(np.mean(cos_vals)) if cos_vals else None,
    }


def simple_f1(pred: str, ref: str) -> float:
    pred_tokens = pred.split()
    ref_tokens = ref.split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_counts: dict[str, int] = {}
    ref_counts: dict[str, int] = {}
    for t in pred_tokens:
        pred_counts[t] = pred_counts.get(t, 0) + 1
    for t in ref_tokens:
        ref_counts[t] = ref_counts.get(t, 0) + 1

    overlap = 0
    for t, c in pred_counts.items():
        overlap += min(c, ref_counts.get(t, 0))

    precision = overlap / max(len(pred_tokens), 1)
    recall = overlap / max(len(ref_tokens), 1)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def rouge_l_f1(pred: str, ref: str) -> float:
    p = pred.split()
    r = ref.split()
    if not p and not r:
        return 1.0
    if not p or not r:
        return 0.0

    dp = [[0] * (len(r) + 1) for _ in range(len(p) + 1)]
    for i in range(1, len(p) + 1):
        for j in range(1, len(r) + 1):
            if p[i - 1] == r[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs = dp[-1][-1]
    prec = lcs / max(len(p), 1)
    rec = lcs / max(len(r), 1)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


class LayerHookRecorder:
    def __init__(self) -> None:
        self.mamba_steps: list[dict[str, Any]] = []
        self.attn_steps: list[dict[str, Any]] = []
        self._handles = []

    def _mamba_hook(self, module, args, kwargs, output):
        layer_idx = getattr(module, "layer_idx", -1)
        row = {
            "layer_idx": int(layer_idx) if isinstance(layer_idx, int) else -1,
            "output_shape": list(output.shape) if torch.is_tensor(output) else None,
        }
        cache = kwargs.get("cache_params") if isinstance(kwargs, dict) else None
        if cache is not None:
            layers = getattr(cache, "layers", [])
            if isinstance(layer_idx, int) and 0 <= layer_idx < len(layers):
                rs = getattr(layers[layer_idx], "recurrent_states", None)
                cs = getattr(layers[layer_idx], "conv_states", None)
                row["recurrent_shape"] = list(rs.shape) if torch.is_tensor(rs) else None
                row["conv_shape"] = list(cs.shape) if torch.is_tensor(cs) else None
        self.mamba_steps.append(row)

    def _attn_hook(self, module, args, kwargs, output):
        layer_idx = kwargs.get("layer_idx", -1) if isinstance(kwargs, dict) else -1
        row = {
            "layer_idx": int(layer_idx) if isinstance(layer_idx, int) else -1,
            "output_shape": list(output[0].shape) if isinstance(output, tuple) and torch.is_tensor(output[0]) else None,
        }
        cache = kwargs.get("past_key_values") if isinstance(kwargs, dict) else None
        if cache is not None and isinstance(layer_idx, int):
            layers = getattr(cache, "layers", [])
            if 0 <= layer_idx < len(layers):
                layer = layers[layer_idx]
                for k, v in vars(layer).items():
                    if torch.is_tensor(v) and any(name in k.lower() for name in ["key", "value", "k_cache", "v_cache", "keys", "values"]):
                        row[f"{k}_shape"] = list(v.shape)
        self.attn_steps.append(row)

    def register(self, model: torch.nn.Module) -> None:
        for _, module in model.named_modules():
            if isinstance(module, Zamba2MambaMixer):
                try:
                    h = module.register_forward_hook(self._mamba_hook, with_kwargs=True)
                except TypeError:
                    h = module.register_forward_hook(lambda m, a, o: None)
                self._handles.append(h)
            elif isinstance(module, Zamba2Attention):
                try:
                    h = module.register_forward_hook(self._attn_hook, with_kwargs=True)
                except TypeError:
                    h = module.register_forward_hook(lambda m, a, o: None)
                self._handles.append(h)

    def clear(self) -> None:
        self.mamba_steps.clear()
        self.attn_steps.clear()

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def to_dict(self) -> dict[str, Any]:
        return {
            "mamba_hook_steps": self.mamba_steps,
            "attention_hook_steps": self.attn_steps,
        }


def config_to_dict(cfg: ExperimentConfig) -> dict[str, Any]:
    return asdict(cfg)
