import math

import torch
import torch.nn as nn


class ScaledDotProductAttention(nn.Module):
    """Multi-head scaled dot-product attention returning values and weights."""

    def __init__(self, scale=None, attention_dropout=0.0):
        super().__init__()
        self.scale = scale
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values):
        _, _, _, head_dim = queries.shape
        scale = self.scale or (1.0 / math.sqrt(head_dim))
        scores = torch.einsum('blhe,bshe->bhls', queries, keys) * scale
        attn = self.dropout(torch.softmax(scores, dim=-1))
        out = torch.einsum('bhls,bshd->blhd', attn, values)
        return out.contiguous(), attn


class AttentionLayer(nn.Module):
    """Multi-head attention projection layer with output normalization."""

    def __init__(self, attention, d_model, n_heads, d_keys=None, d_values=None):
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values):
        batch, q_len, _ = queries.shape
        _, k_len, _ = keys.shape
        heads = self.n_heads

        q = self.query_projection(queries).view(batch, q_len, heads, -1)
        k = self.key_projection(keys).view(batch, k_len, heads, -1)
        v = self.value_projection(values).view(batch, k_len, heads, -1)

        out, attn = self.inner_attention(q, k, v)
        out = out.view(batch, q_len, -1)
        return self.norm(self.out_projection(out)), attn
