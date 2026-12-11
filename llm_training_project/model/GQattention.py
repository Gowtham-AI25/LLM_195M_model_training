import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from llm_training_project.model.RMSNorm import RMSNorm


class Grouped_Query_Attention(nn.Module):
    def __init__(self, config, rope: nn.Module):
        super().__init__()

        self.emb_dim = config.emb_dim
        self.num_q_heads = config.num_q_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.group_size = self.num_q_heads // self.num_kv_heads
        self.bias = config.bias
        self.rope = rope
        self.dropout_p = config.dropout_rate

        self.total_dim_q = self.num_q_heads * self.head_dim
        self.total_dim_kv = self.num_kv_heads * self.head_dim

        # Fused QKV projection
        self.qkv_proj = nn.Linear(
            self.emb_dim,
            self.total_dim_q + 2 * self.total_dim_kv,
            bias=self.bias
        )

        # Output projection
        self.out_proj = nn.Linear(self.total_dim_q, self.emb_dim, bias=self.bias)

        # QK-Norm (normalizes across head_dim before RoPE)
        self.q_norm = RMSNorm(self.head_dim, eps=config.eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.eps)

        # Value Residual mixing gate per KV head (sigmoid(0.0) = 0.5 at init)
        self.v_res_lambda = nn.Parameter(torch.zeros(1, self.num_kv_heads, 1, 1))

        self._init_weights(config)

    def _init_weights(self, config):
        n_layers = config.n_blocks
        base_std = 0.02 / math.sqrt(n_layers)

        ratio = self.num_q_heads / self.num_kv_heads
        kv_scale = 1.0 / math.sqrt(ratio)

        with torch.no_grad():
            w = self.qkv_proj.weight
            q_end = self.total_dim_q
            k_end = q_end + self.total_dim_kv

            nn.init.normal_(w[:q_end], mean=0.0, std=base_std)
            nn.init.normal_(w[q_end:k_end], mean=0.0, std=base_std * kv_scale)
            nn.init.normal_(w[k_end:], mean=0.0, std=base_std * kv_scale)
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=base_std)

            if self.bias:
                nn.init.zeros_(self.qkv_proj.bias)
                nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        v0: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.size()

        # 1. Fused QKV projection & split
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(
            [self.total_dim_q, self.total_dim_kv, self.total_dim_kv],
            dim=-1
        )

        # 2. Reshape to (B, Heads, T, head_dim)
        q = q.view(B, T, self.num_q_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # 3. QK-Norm before RoPE
        q = self.q_norm(q)
        k = self.k_norm(k)

        # 4. Apply RoPE
        q, k = self.rope(q, k)

        # 5. Value Residual (save Block 0's v as v0; blend into later blocks)
        if v0 is None:
            v0 = v
        else:
            lam = torch.sigmoid(self.v_res_lambda).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        # 6. Scaled Dot-Product Attention with native GQA
        attn = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=(attn_mask is None),
            enable_gqa=(self.group_size > 1),
        )

        # 7. Merge heads and project output
        out = attn.transpose(1, 2).contiguous().view(B, T, self.total_dim_q)
        return self.out_proj(out), v0
