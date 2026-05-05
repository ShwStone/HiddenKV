"""
RoPE positional encoding utilities for KV cache manipulation.
Works for both Zamba2 and Qwen2.5 (and any model using standard pairwise RoPE).
"""

import math

import torch
import torch.nn.functional as F


def apply_rope_shift(keys: torch.Tensor, shift: int, theta: float = 10000.0) -> torch.Tensor:
    """Apply incremental RoPE rotation by `shift` positions on cached keys.

    Args:
        keys: Tensor of shape [..., seq_len, head_dim]
        shift: Number of positions to rotate (can be negative).
        theta: RoPE base frequency (default 10000.0).

    Returns:
        Rotated keys with same shape as input.
    """
    if shift == 0:
        return keys
    if keys.shape[-1] < 2:
        return keys

    d = keys.shape[-1]
    rot_dim = (d // 2) * 2
    half = rot_dim // 2
    if half == 0:
        return keys

    x_rot = keys[..., :rot_dim]
    x_pass = keys[..., rot_dim:]

    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]

    device = keys.device
    dtype = keys.dtype if keys.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64) else torch.float32

    if torch.is_tensor(theta):
        # theta is already inv_freq (e.g. passed from model.rotary_emb.inv_freq)
        inv_freq = theta.to(device=device, dtype=torch.float32)
        if inv_freq.shape[0] != half:
            raise ValueError(f"inv_freq length {inv_freq.shape[0]} does not match half_dim {half}")
    else:
        # theta is the base frequency, compute inv_freq
        freq_idx = torch.arange(half, device=device, dtype=torch.float32)
        inv_freq = torch.pow(
            torch.tensor(float(theta), device=device, dtype=torch.float32),
            -2.0 * freq_idx / float(rot_dim),
        )
    angle = float(shift) * inv_freq

    cos = torch.cos(angle).to(dtype=dtype).view(1, 1, 1, half)
    sin = torch.sin(angle).to(dtype=dtype).view(1, 1, 1, half)

    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    y_rot = torch.cat([y1, y2], dim=-1)
    return torch.cat([y_rot, x_pass], dim=-1)


def compute_kv_deviation(kv_reuse, kv_full) -> float:
    """Compute L2 deviation between two KV tuples (K, V).

    Args:
        kv_reuse: tuple (K_reuse, V_reuse)
        kv_full: tuple (K_full, V_full)

    Returns:
        Scalar L2 distance averaged over K and V.
    """
    k_reuse, v_reuse = kv_reuse
    k_full, v_full = kv_full
    d_k = torch.norm(k_reuse - k_full, p=2).item()
    d_v = torch.norm(v_reuse - v_full, p=2).item()
    return (d_k + d_v) / 2.0


def compute_token_wise_kv_deviation(k_reuse: torch.Tensor, v_reuse: torch.Tensor,
                                     k_full: torch.Tensor, v_full: torch.Tensor,
                                     use_k_only: bool = False) -> torch.Tensor:
    """Compute per-token L2 deviation between reused and full KV.

    Args:
        k_reuse, v_reuse: [batch, num_kv_heads, seq_len, head_dim]
        k_full, v_full: same shape
        use_k_only: if True, only use K deviation (K is more critical for attention)

    Returns:
        deviations: [seq_len] per-token L2 norms averaged over K and V.
    """
    # [batch, heads, seq, dim] -> [seq]
    d_k = torch.norm(k_reuse - k_full, p=2, dim=(0, 1, 3))
    if use_k_only:
        return d_k
    d_v = torch.norm(v_reuse - v_full, p=2, dim=(0, 1, 3))
    return (d_k + d_v) / 2.0
