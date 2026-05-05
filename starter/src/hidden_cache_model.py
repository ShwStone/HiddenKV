from typing import Optional, Tuple, Union, List

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.gpt2.modeling_gpt2 import GPT2Attention, GPT2SdpaAttention
from transformers.models.opt.modeling_opt import OPTAttention
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention

from transformers.models.mamba2.modeling_mamba2 import Mamba2Block

def hidden_qkv_calc(attn_module: GPT2Attention, hidden_states: torch.Tensor, layer_past: Optional[Tuple[torch.Tensor]], use_cache: bool):

    if layer_past is None:
        hidden_cache = hidden_states
    elif isinstance(layer_past, tuple) and len(layer_past) == 1 and torch.is_tensor(layer_past[0]):
        hidden_cache = torch.cat((layer_past[0], hidden_states), dim=-2)
    else:
        raise ValueError("Injected GPT2HiddenCacheAttention expects layer_past to be None or (hidden_cache, ...)")
    
    query = attn_module.q_proj(hidden_states)
    kv_all = attn_module.kv_proj(hidden_cache)
    key, value = kv_all.split(attn_module.split_size, dim=2)

    present = (hidden_cache, ) if use_cache else None
    return query, key, value, present

class GPT2HiddenCacheAttention(GPT2Attention):
    """GPT2Attention replacement that stores hidden-state cache instead of KV cache.

    Note:
    - This implementation is aligned with transformers==4.46.0 GPT-2 API.
    - `layer_past` is expected to be either:
      1) None
      2) a single-element tuple: (hidden_cache,)
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
    
    def _attn_decode(self, query, hidden_cache, attention_mask=None, head_mask=None):
        # query shape: [batch_size, num_heads, q_len, head_dim]
        # hidden_cache shape: [batch_size, seq_len, hidden_dim]
        B, N_h, Q, d = query.shape
        N = hidden_cache.size(1)
        D = hidden_cache.size(2) # D 也就是 num_heads * head_dim

        # kv_proj.weight.shape = [2D, D]
        W_k, W_v = self.kv_proj.weight.chunk(2, dim=0) # [D, D]
        _, b_v = self.kv_proj.bias.chunk(2, dim=0)     # [D]

        W_k = W_k.view(N_h, d, D)         # [N_h, head_dim, hidden_dim]
        W_v = W_v.view(N_h, d, D)         # [N_h, head_dim, hidden_dim]
        b_v = b_v.view(N_h, 1, d)         # [N_h, 1, head_dim]

        # ==========================================
        # 第一步：计算 Attention Scores -> (Q @ W_k) @ H^T + Q @ b_k
        # ==========================================
        # P = Q @ W_k -> 形状 [B, N_h, Q, D]
        P = torch.matmul(query, W_k)
        
        # 将 Nh 和 Q 合并，避免 [B, N_h, Q, D] 与 [B, 1, D, N] 的广播开销。
        # [B, N_h, Q, D] -> [B, N_h*Q, D]
        P_flat = P.reshape(B, N_h * Q, D)
        # 不转置 hidden_cache，改为转置 Q 侧张量:
        # [B, N, D] @ [B, D, N_h*Q] -> [B, N, N_h*Q] -> [B, N_h*Q, N] -> [B, N_h, Q, N]
        attn_scores_nrq = torch.bmm(hidden_cache, P_flat.transpose(1, 2))
        attn_weights = attn_scores_nrq.transpose(1, 2).view(B, N_h, Q, N)
        
        # 由于 Softmax 的平移不变性，加常数在数学上会被抵消

        # ==========================================
        # 第二步：原汁原味的 Scaling 与 Masking
        # ==========================================
        if self.scale_attn_weights:
            attn_weights = attn_weights / (d ** 0.5)
        
        if self.scale_attn_by_inverse_layer_idx:
            attn_weights = attn_weights / float(self.layer_idx + 1)

        if attention_mask is not None:
            # 应用 Padding Mask
            attn_weights = attn_weights + attention_mask

        attn_weights = F.softmax(attn_weights, dim=-1)
        if attn_weights.dtype != hidden_cache.dtype:
            attn_weights = attn_weights.to(dtype=hidden_cache.dtype)
        attn_weights = self.attn_dropout(attn_weights)

        if head_mask is not None:
            attn_weights = attn_weights * head_mask

        # ==========================================
        # 第三步：计算输出 -> (A @ H) @ W_v^T + b_v
        # ==========================================
        # M = A @ H，先合并 Nh 和 Q: [B, N_h*Q, N] @ [B, N, D] -> [B, N_h*Q, D]
        M = torch.bmm(attn_weights.reshape(B, N_h * Q, N), hidden_cache).view(B, N_h, Q, D)
        
        # 不转置 W_v，改为转置 Q 侧张量:
        # [N_h, d, D] @ [B, N_h, D, Q] -> [B, N_h, d, Q] -> [B, N_h, Q, d]
        attn_output = torch.matmul(W_v.unsqueeze(0), M.transpose(-1, -2)).transpose(-1, -2)
        attn_output = attn_output + b_v

        return attn_output, attn_weights
        
    def forward(
        self,
        hidden_states: Optional[Tuple[torch.FloatTensor]],
        layer_past: Optional[Tuple[torch.Tensor]] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = False,
        output_attentions: Optional[bool] = False,
    ) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor]], ...]:
        if encoder_hidden_states is not None:
            return super().forward(
                hidden_states=hidden_states,
                layer_past=layer_past,
                attention_mask=attention_mask,
                head_mask=head_mask,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                use_cache=use_cache,
                output_attentions=output_attentions,
            )
        
        if layer_past is None:
            hidden_cache = hidden_states
            query, key, value, present = hidden_qkv_calc(self, hidden_states, layer_past, use_cache)

            query = self._split_heads(query, self.num_heads, self.head_dim)
            key = self._split_heads(key, self.num_heads, self.head_dim)
            value = self._split_heads(value, self.num_heads, self.head_dim)

            attn_output, attn_weights = self._attn(
                query,
                key,
                value,
                attention_mask,
                head_mask,
            )

        elif isinstance(layer_past, tuple) and len(layer_past) == 1 and torch.is_tensor(layer_past[0]):
            hidden_cache = torch.cat((layer_past[0], hidden_states), dim=-2)
            present = (hidden_cache, ) if use_cache else None
            
            query = self.q_proj(hidden_states)
            query = self._split_heads(query, self.num_heads, self.head_dim)

            attn_output, attn_weights = self._attn_decode(
                query,
                hidden_cache,
                attention_mask,
                head_mask,
            )

        else:
            raise ValueError("Injected GPT2HiddenCacheAttention expects layer_past to be None or (hidden_cache, )")

        attn_output = self._merge_heads(attn_output, self.num_heads, self.head_dim)
        attn_output = self.c_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)

        outputs = (attn_output, present)
        if output_attentions:
            outputs += (attn_weights,)
        
        return outputs
    
class GPT2HiddenCacheSdpaAttention(GPT2SdpaAttention):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(
        self,
        hidden_states: Optional[Tuple[torch.FloatTensor]],
        layer_past: Optional[Tuple[torch.Tensor]] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = False,
        output_attentions: Optional[bool] = False,
    ) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor]], ...]:
        if encoder_hidden_states or output_attentions or head_mask is not None:
            return super().forward(
                hidden_states=hidden_states,
                layer_past=layer_past,
                attention_mask=attention_mask,
                head_mask=head_mask,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                use_cache=use_cache,
                output_attentions=output_attentions,
            )

        bsz, q_len, _ = hidden_states.size()
        
        query, key, value, present = hidden_qkv_calc(self, hidden_states, layer_past, use_cache)

        query = self._split_heads(query, self.num_heads, self.head_dim)
        key = self._split_heads(key, self.num_heads, self.head_dim)
        value = self._split_heads(value, self.num_heads, self.head_dim)

        # Avoid torch==2.1.2 specific bug for the memory-efficient backend in SDPA
        if self.require_contiguous_qkv and query.device.type == "cuda" and attention_mask is not None:
            query = query.contiguous()
            key = key.contiguous()
            value = value.contiguous()

        # We dispatch to SDPA's Flash Attention or Efficient kernels via this `is_causal` if statement instead of an inline conditional assignment
        # in SDPA to support both torch.compile's dynamic shapes and full graph options. An inline conditional prevents dynamic shapes from compiling.
        is_causal = True if attention_mask is None and q_len > 1 else False

        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=self.attn_dropout.p if self.training else 0.0,
            is_causal=is_causal,
        )

        # Reshape outputs
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(bsz, q_len, self.embed_dim)

        # Final projection
        attn_output = self.c_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)

        return attn_output, present, None

def replace_c_attn_with_linear(attn_module):
    if not hasattr(attn_module, "c_attn"):
        return 

    split_size = attn_module.split_size
    hidden_size = attn_module.embed_dim
    
    q_proj = nn.Linear(hidden_size, split_size)
    kv_proj = nn.Linear(hidden_size, split_size * 2)
    
    q_proj.weight.data = attn_module.c_attn.weight[:, :split_size].t().contiguous()
    q_proj.bias.data = attn_module.c_attn.bias[:split_size].contiguous()
    
    kv_proj.weight.data = attn_module.c_attn.weight[:, split_size:].t().contiguous()
    kv_proj.bias.data = attn_module.c_attn.bias[split_size:].contiguous()
    
    attn_module.q_proj = q_proj
    attn_module.kv_proj = kv_proj
    
    del attn_module.c_attn

def inject_hidden_cache_mechanism(model: AutoModelForCausalLM) -> int:
    replaced = 0
    for name, module in reversed(list(model.named_modules())):
        if not isinstance(module, GPT2Attention):
            continue
        if module.is_cross_attention:
            continue

        parent_name = name.rsplit(".", 1)[0] if "." in name else ""
        child_name = name.rsplit(".", 1)[-1]
        parent = model.get_submodule(parent_name) if parent_name else model

        if isinstance(module, GPT2SdpaAttention):
            new_attn = GPT2HiddenCacheSdpaAttention(
                model.config,
                is_cross_attention=module.is_cross_attention,
                layer_idx=module.layer_idx,
            )
        else:
            new_attn = GPT2HiddenCacheAttention(
                model.config,
                is_cross_attention=module.is_cross_attention,
                layer_idx=module.layer_idx,
            )

        new_attn.load_state_dict(module.state_dict())
        replace_c_attn_with_linear(new_attn)

        new_attn.to(device=module.c_attn.weight.device, dtype=module.c_attn.weight.dtype)
        setattr(parent, child_name, new_attn)
        replaced += 1

    return replaced


def self_test_same_token_logits() -> None:
    model_id = "hf-internal-testing/tiny-random-gpt2"
    device = "cuda"
    repeats = 8

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, attn_implementation="eager")
    model.to(device)

    replaced = inject_hidden_cache_mechanism(model)
    model.eval()

    token_id = tokenizer.encode("A", add_special_tokens=False)[0]
    input_ids = torch.tensor([[token_id]*1], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)

    logits_list: list[torch.Tensor] = []
    with torch.no_grad():
        for _ in range(repeats):
            out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
            logits_list.append(out.logits[:, -1, :].detach().cpu())

    ref = logits_list[0]
    max_abs_diff = 0.0
    all_identical = True
    for cur in logits_list[1:]:
        diff = float((cur - ref).abs().max().item())
        max_abs_diff = max(max_abs_diff, diff)
        if not torch.equal(cur, ref):
            all_identical = False

    print("[self-test] injected same-token logits consistency")
    print(f"model_id={model_id}")
    print(f"replaced_layers={replaced}")
    print(f"repeats={repeats}")
    print(f"all_identical={all_identical}")
    print(f"max_abs_diff={max_abs_diff:.6e}")


if __name__ == "__main__":
    self_test_same_token_logits()
