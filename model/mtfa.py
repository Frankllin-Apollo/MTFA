import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import AttentionLayer, ScaledDotProductAttention
from .lfma import LFMA
from .multiscale_conv import DualScaleConv


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        encoding = torch.zeros(max_len, d_model).float()
        position = torch.arange(max_len).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float()
            * -(math.log(10000.0) / d_model)
        ).exp()
        encoding[:, 0::2] = torch.sin(position * div_term)
        encoding[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', encoding.unsqueeze(0))

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super().__init__()
        self.token_conv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=1,
            padding_mode='circular',
            bias=False,
        )
        nn.init.kaiming_normal_(
            self.token_conv.weight, mode='fan_in', nonlinearity='leaky_relu'
        )

    def forward(self, x):
        return self.token_conv(x.permute(0, 2, 1)).transpose(1, 2)


class DataEmbedding(nn.Module):
    def __init__(self, c_in, d_model, dropout=0.0):
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.value_embedding(x) + self.position_embedding(x))


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.0, activation='gelu'):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == 'relu' else F.gelu

    def forward(self, q, k, v):
        delta, attn = self.attention(q, k, v)
        q = self.norm1(q + self.dropout(delta))
        hidden = self.dropout(self.activation(self.conv1(q.transpose(-1, 1))))
        hidden = self.dropout(self.conv2(hidden).transpose(1, 2))
        return self.norm2(q + hidden), attn


class SharedEncoder(nn.Module):
    def __init__(self, layers, norm_layer=None):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer

    def forward(self, q, k, v, self_attn=False):
        attentions = []
        for layer in self.layers:
            if self_attn:
                q, attn = layer(q, q, q)
            else:
                q, attn = layer(q, k, v)
            attentions.append(attn)
        if self.norm is not None:
            q = self.norm(q)
        return q, attentions


class MTFA(nn.Module):
    """MTFA: Multivariate Time Series Anomaly Detection via Structured Spectral
    Interaction and Frequency-Conditioned Association Learning.

    Components:
        - MTM:  Dual-scale depthwise convolution + shared-encoder self-attention.
        - LFMA: Parallel intra-band and inter-band complex Fourier attention.
        - FCM:  Frequency-conditioned shared-encoder cross-attention over MTM features.
    """

    def __init__(
        self,
        win_size=100,
        enc_in=38,
        c_out=38,
        d_model=512,
        n_heads=8,
        e_layers=3,
        d_ff=512,
        dropout=0.0,
        activation='gelu',
        small_kernel=2,
        large_kernel=7,
        n_bands=3,
        band_size=17,
        freq_d_model=64,
        freq_intra_heads=4,
        freq_inter_heads=2,
        freq_e_layers=1,
        freq_d_ff=128,
    ):
        super().__init__()
        # Preserve parameter initialization order for reproducible seeding
        self.fcm_embedding = DataEmbedding(enc_in, d_model, dropout)
        self.lfma = LFMA(
            win_size=win_size,
            n_bands=n_bands,
            band_size=band_size,
            d_model=freq_d_model,
            intra_heads=freq_intra_heads,
            inter_heads=freq_inter_heads,
            e_layers=freq_e_layers,
            d_ff=freq_d_ff,
            dropout=dropout,
        )
        self.mtm_embedding = DataEmbedding(enc_in, d_model, dropout)
        self.mtm_conv = DualScaleConv(
            d_model=d_model,
            small_kernel=small_kernel,
            large_kernel=large_kernel,
        )
        self.encoder = SharedEncoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        ScaledDotProductAttention(attention_dropout=dropout),
                        d_model,
                        n_heads,
                    ),
                    d_model=d_model,
                    d_ff=d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(e_layers)
            ],
            norm_layer=nn.LayerNorm(d_model),
        )
        self.projection = nn.Linear(d_model, c_out, bias=True)

    def forward(self, x):
        # Frequency-conditioned query via LFMA
        x_freq = self.lfma(x)
        query = self.fcm_embedding(x_freq)

        # Multiscale temporal representation via MTM
        temporal_in = self.mtm_conv(self.mtm_embedding(x))
        h_mtm, attn_mtm = self.encoder(temporal_in, temporal_in, temporal_in, self_attn=True)

        # Frequency-conditioned cross-attention via shared encoder
        h_fcm, attn_fcm = self.encoder(query, h_mtm, h_mtm, self_attn=False)

        rec_mtm = self.projection(h_mtm)
        rec_fcm = self.projection(h_fcm)
        return rec_mtm, rec_fcm, attn_mtm, attn_fcm
