"""
Verify that apply_rope_shift correctly shifts RoPE-encoded keys from position 0
to position `shift`.

The model internally applies RoPE during attention forward:
    k_pos = apply_rotary_pos_emb(k_raw, cos[pos], sin[pos])

Our apply_rope_shift is supposed to do:
    k_{pos+shift} = apply_rope_shift(k_pos, shift=shift)

We verify that for each position p:
    apply_rope_shift(apply_rotary_pos_emb(k_raw, cos[p], sin[p]), shift=shift)
    == apply_rotary_pos_emb(k_raw, cos[p+shift], sin[p+shift])
"""

import os
import sys
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(__file__))
from rope_utils import apply_rope_shift


def verify_model(model_id: str, model_name: str, device: str = "cuda") -> dict:
    print(f"\n=== Verifying {model_name} ({model_id}) ===")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch.float32,
        device_map=None,
    )
    model.to(device)
    model.eval()

    # Find rotary_emb module
    rotary_emb = None
    for name, mod in model.named_modules():
        if "rotary" in name.lower() and hasattr(mod, "inv_freq"):
            rotary_emb = mod
            break
    assert rotary_emb is not None, "No rotary_emb found"

    # Find first attention layer for head_dim
    attn_layer = None
    for i, layer in enumerate(model.model.layers):
        if hasattr(layer, "self_attn"):
            attn_layer = layer.self_attn
            break
        elif hasattr(getattr(layer, "shared_transformer", None), "self_attn"):
            attn_layer = layer.shared_transformer.self_attn
            break
    head_dim = attn_layer.head_dim
    num_kv_heads = getattr(
        attn_layer, "num_key_value_heads",
        getattr(attn_layer, "num_attention_heads", 1)
    )

    # Import model-specific apply_rotary_pos_emb
    if "qwen2" in model_id.lower():
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
    elif "zamba2" in model_id.lower():
        from transformers.models.zamba2.modeling_zamba2 import apply_rotary_pos_emb
    else:
        raise ValueError(f"Unsupported model: {model_id}")

    seq_len = 10
    shift = 5
    total_len = seq_len + shift

    # Raw key tensor (before any RoPE)
    k_raw = torch.randn(1, num_kv_heads, seq_len, head_dim, device=device, dtype=torch.float32)

    # Generate cos/sin for positions 0..total_len-1
    position_ids = torch.arange(total_len, device=device).unsqueeze(0)
    with torch.no_grad():
        cos_all, sin_all = rotary_emb(k_raw, position_ids)
    # cos_all, sin_all: [1, total_len, head_dim]

    max_diff = 0.0
    for p in range(seq_len):
        # Step 1: Model encodes token at position p
        k_at_p = apply_rotary_pos_emb(
            q=k_raw[:, :, p:p + 1, :].clone(),
            k=k_raw[:, :, p:p + 1, :].clone(),
            cos=cos_all[:, p:p + 1, :],
            sin=sin_all[:, p:p + 1, :],
            unsqueeze_dim=1,
        )[1]  # [1, heads, 1, dim]

        # Step 2: Our shift moves it to position p+shift
        k_shifted_ours = apply_rope_shift(
            k_at_p.clone(),
            shift=shift,
            theta=rotary_emb.inv_freq,
        )

        # Step 3: Reference: model directly encodes at position p+shift
        k_at_p_plus_shift = apply_rotary_pos_emb(
            q=k_raw[:, :, p:p + 1, :].clone(),
            k=k_raw[:, :, p:p + 1, :].clone(),
            cos=cos_all[:, p + shift:p + shift + 1, :],
            sin=sin_all[:, p + shift:p + shift + 1, :],
            unsqueeze_dim=1,
        )[1]

        diff = (k_shifted_ours - k_at_p_plus_shift).abs().max().item()
        max_diff = max(max_diff, diff)

    print(f"  head_dim={head_dim}, kv_heads={num_kv_heads}")
    print(f"  theta_base first 3: {rotary_emb.inv_freq[:3].tolist()}")
    print(f"  Max diff across all positions (shift={shift}): {max_diff:.2e}")

    del model
    torch.cuda.empty_cache()

    return {
        "model_name": model_name,
        "model_id": model_id,
        "head_dim": head_dim,
        "num_kv_heads": num_kv_heads,
        "max_diff": max_diff,
        "passed": max_diff < 1e-4,
    }


def main():
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    results = []
    results.append(verify_model("Qwen/Qwen2.5-3B-Instruct", "qwen", device))
    results.append(verify_model("Zyphra/Zamba2-1.2B-instruct", "zamba2", device))

    print("\n" + "=" * 60)
    print("RoPE Verification Summary")
    print("=" * 60)
    all_passed = True
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"  [{status}] {r['model_name']:8s}  max_diff={r['max_diff']:.2e}")
        if not r["passed"]:
            all_passed = False
    print("=" * 60)
    if all_passed:
        print("All RoPE verifications PASSED.")
    else:
        print("Some RoPE verifications FAILED!")
        sys.exit(1)


if __name__ == "__main__":
    main()
