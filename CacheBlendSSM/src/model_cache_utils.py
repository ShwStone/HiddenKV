"""
Model-specific cache access utilities.
Abstracts away differences between Zamba2 and Qwen2.5 cache APIs.
"""

import math
from typing import Any, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel


def get_attention_kv(cache: Any, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract (keys, values) tensors for a given layer from the model cache.

    Works for both Zamba2 and Qwen2.5 (both use DynamicCache with .layers).
    """
    layers = getattr(cache, "layers", None)
    if layers is None or layer_idx < 0 or layer_idx >= len(layers):
        raise ValueError(f"Invalid layer_idx {layer_idx}, cache has {len(layers) if layers else 0} layers")
    layer = layers[layer_idx]
    keys = getattr(layer, "keys", None)
    values = getattr(layer, "values", None)
    if keys is None or values is None:
        raise ValueError(f"Layer {layer_idx} missing keys/values attributes")
    return keys, values


def get_rope_theta(model: PreTrainedModel, layer_idx: Optional[int] = None) -> float:
    """Get RoPE base frequency for a model's attention layer.

    Handles various RoPE implementations (rotary_emb module, rotary_fn,
    rope_scaling config, etc.).
    """
    config = model.config

    # Try config-level rope_scaling first (Qwen2.5, newer transformers)
    rope_scaling = getattr(config, "rope_scaling", None)
    if isinstance(rope_scaling, dict):
        theta = rope_scaling.get("rope_theta")
        if isinstance(theta, (int, float)) and theta > 0:
            return float(theta)

    # Try direct config rope_theta
    theta = getattr(config, "rope_theta", None)
    if isinstance(theta, (int, float)) and theta > 0:
        return float(theta)

    # Try attention module-level rotary_emb (older Llama-style)
    if layer_idx is None:
        for i, layer in enumerate(model.model.layers):
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                attn = getattr(getattr(layer, "shared_transformer", None), "self_attn", None)
            if attn is not None:
                layer_idx = i
                break
        if layer_idx is None:
            raise ValueError("Cannot find any attention module in model")

    layer = model.model.layers[layer_idx]
    attn = getattr(layer, "self_attn", None)
    if attn is None:
        attn = getattr(getattr(layer, "shared_transformer", None), "self_attn", None)
    if attn is None:
        raise ValueError(f"Cannot find attention module for layer {layer_idx}")

    rotary_emb = getattr(attn, "rotary_emb", None)
    if rotary_emb is not None:
        base = getattr(rotary_emb, "base", None)
        if isinstance(base, (int, float)) and base > 0:
            return float(base)
        theta = getattr(rotary_emb, "theta", None)
        if isinstance(theta, (int, float)) and theta > 0:
            return float(theta)

    # Last resort: inspect rope_scaling again with different keys
    if isinstance(rope_scaling, dict):
        for key in ["factor", "original_max_position_embeddings", "type"]:
            if key in rope_scaling:
                # If rope_scaling exists but no theta, likely default 10000
                pass

    return 10000.0


def get_num_attention_layers(model: PreTrainedModel) -> int:
    """Return total number of layers (including non-attention layers)."""
    return len(model.model.layers)


def get_attention_layer_indices(model: PreTrainedModel) -> list[int]:
    """Return indices of layers that contain attention modules.

    For pure Transformer (Qwen), this is all layers.
    For Hybrid (Zamba2), this is only layers with self_attn.
    """
    indices = []
    for i, layer in enumerate(model.model.layers):
        if hasattr(layer, "self_attn"):
            indices.append(i)
        elif hasattr(getattr(layer, "shared_transformer", None), "self_attn"):
            indices.append(i)
    return indices


def get_num_key_value_heads(model: PreTrainedModel, layer_idx: int = 0) -> int:
    """Get number of KV heads (for GQA detection)."""
    layer = model.model.layers[layer_idx]
    attn = getattr(layer, "self_attn", None)
    if attn is None:
        attn = getattr(getattr(layer, "shared_transformer", None), "self_attn", None)
    if attn is None:
        return 1
    return getattr(attn, "num_key_value_heads", getattr(attn, "num_attention_heads", 1))


def get_head_dim(model: PreTrainedModel, layer_idx: int = 0) -> int:
    """Get attention head dimension."""
    layer = model.model.layers[layer_idx]
    attn = getattr(layer, "self_attn", None)
    if attn is None:
        attn = getattr(getattr(layer, "shared_transformer", None), "self_attn", None)
    if attn is None:
        config = model.config
        hidden = getattr(config, "hidden_size", getattr(config, "d_model", 768))
        heads = getattr(config, "num_attention_heads", 12)
        return hidden // heads
    return getattr(attn, "head_dim", getattr(attn, "hidden_size", 768) // getattr(attn, "num_attention_heads", 12))
