import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ComplexFrequencyEmbedding(nn.Module):
    """Embed complex Fourier coefficients with learnable band and sinusoidal position encodings."""

    def __init__(self, d_model, band_size=17, n_bands=3, dropout=0.0):
        super().__init__()
        self.value_projection = nn.Linear(2, d_model)
        self.band_embedding = nn.Parameter(torch.empty(1, 1, n_bands, 1, d_model))
        self.input_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            'position_embedding',
            self._sinusoidal_position(band_size, d_model),
        )
        nn.init.xavier_uniform_(self.value_projection.weight)
        nn.init.zeros_(self.value_projection.bias)
        nn.init.normal_(self.band_embedding, mean=0.0, std=0.02)

    @staticmethod
    def _sinusoidal_position(length, d_model):
        position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * -(math.log(10000.0) / d_model)
        )
        encoding = torch.zeros(length, d_model)
        encoding[:, 0::2] = torch.sin(position * div_term)
        if d_model > 1:
            encoding[:, 1::2] = torch.cos(position * div_term[:encoding[:, 1::2].shape[1]])
        return encoding.view(1, 1, 1, length, d_model)

    def forward(self, x):
        hidden = self.value_projection(x)
        hidden = hidden + self.band_embedding
        hidden = hidden + self.position_embedding.to(dtype=hidden.dtype)
        return self.dropout(self.input_norm(hidden))


class MultiHeadFrequencyAttention(nn.Module):
    """Multi-head self-attention along either the intra-band or inter-band spectral axis."""

    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError('d_model must be divisible by n_heads')
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        self.q_projection = nn.Linear(d_model, d_model)
        self.k_projection = nn.Linear(d_model, d_model)
        self.v_projection = nn.Linear(d_model, d_model)
        self.out_projection = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self):
        for proj in (
            self.q_projection,
            self.k_projection,
            self.v_projection,
            self.out_projection,
        ):
            nn.init.xavier_uniform_(proj.weight)
            nn.init.zeros_(proj.bias)

    def forward(self, x):
        batch, length, d_model = x.shape
        q = self.q_projection(x).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_projection(x).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_projection(x).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(self.dropout(attn), v)
        out = out.transpose(1, 2).contiguous().view(batch, length, d_model)
        return self.out_projection(out)


class LFMAEncoderLayer(nn.Module):
    """Parallel intra-band and inter-band spectral attention with residual fusion and FFN."""

    def __init__(self, d_model, intra_heads, inter_heads, d_ff, dropout=0.0):
        super().__init__()
        self.intra_attention = MultiHeadFrequencyAttention(d_model, intra_heads, dropout)
        self.inter_attention = MultiHeadFrequencyAttention(d_model, inter_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self._last_intra_out = None
        self._last_inter_out = None
        nn.init.xavier_uniform_(self.linear1.weight)
        nn.init.xavier_uniform_(self.linear2.weight)
        nn.init.zeros_(self.linear1.bias)
        nn.init.zeros_(self.linear2.bias)

    def forward(self, x):
        batch, channels, bands, positions, d_model = x.shape

        intra_in = x.reshape(batch * channels * bands, positions, d_model)
        intra_out = self.intra_attention(intra_in).reshape(
            batch, channels, bands, positions, d_model
        )

        inter_in = x.permute(0, 1, 3, 2, 4).reshape(
            batch * channels * positions, bands, d_model
        )
        inter_out = (
            self.inter_attention(inter_in)
            .reshape(batch, channels, positions, bands, d_model)
            .permute(0, 1, 3, 2, 4)
        )

        # Cache branch representations only in eval mode for inference-time dual-axis consistency.
        if not self.training:
            self._last_intra_out = intra_out
            self._last_inter_out = inter_out
        else:
            self._last_intra_out = None
            self._last_inter_out = None

        hidden = self.norm1(x + self.dropout(intra_out) + self.dropout(inter_out))
        ff = self.linear2(self.dropout(F.gelu(self.linear1(hidden))))
        return self.norm2(hidden + self.dropout(ff))


class LFMA(nn.Module):
    """Learnable Frequency Attention Module: parallel intra-band and inter-band
    attention over complex RFFT coefficients."""

    def __init__(
        self,
        win_size=100,
        n_bands=3,
        band_size=17,
        d_model=64,
        intra_heads=4,
        inter_heads=2,
        e_layers=1,
        d_ff=128,
        dropout=0.0,
    ):
        super().__init__()
        n_freq = win_size // 2 + 1
        if n_bands * band_size != n_freq:
            raise ValueError(
                f'n_bands * band_size ({n_bands}*{band_size}) must equal '
                f'win_size // 2 + 1 ({n_freq})'
            )
        if min(d_model, intra_heads, inter_heads, e_layers, d_ff) <= 0:
            raise ValueError('LFMA dimensions must be positive')
        if d_model % intra_heads != 0 or d_model % inter_heads != 0:
            raise ValueError('LFMA d_model must be divisible by both head counts')

        self.win_size = win_size
        self.n_bands = n_bands
        self.band_size = band_size
        self.embedding = ComplexFrequencyEmbedding(
            d_model=d_model,
            band_size=band_size,
            n_bands=n_bands,
            dropout=dropout,
        )
        self.layers = nn.ModuleList([
            LFMAEncoderLayer(
                d_model=d_model,
                intra_heads=intra_heads,
                inter_heads=inter_heads,
                d_ff=d_ff,
                dropout=dropout,
            )
            for _ in range(e_layers)
        ])
        self.output_projection = nn.Linear(d_model, 2)
        nn.init.xavier_uniform_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

        endpoint_imag_mask = torch.ones(1, 1, n_freq)
        endpoint_imag_mask[..., 0] = 0.0
        if win_size % 2 == 0:
            endpoint_imag_mask[..., -1] = 0.0
        self.register_buffer('endpoint_imag_mask', endpoint_imag_mask)

    def _split_bands(self, spectrum):
        batch, channels, _ = spectrum.shape
        return spectrum.reshape(batch, channels, self.n_bands, self.band_size)

    @staticmethod
    def _to_real_imag(bands):
        return torch.stack([bands.real, bands.imag], dim=-1)

    def _restore_spectrum(self, coeffs):
        real = coeffs[..., 0].flatten(start_dim=-2)
        imag = coeffs[..., 1].flatten(start_dim=-2)
        imag = imag * self.endpoint_imag_mask.to(dtype=imag.dtype)
        return torch.complex(real, imag)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1] != self.win_size:
            raise ValueError(f'Expected input [B, {self.win_size}, C], got {tuple(x.shape)}')
        spectrum = torch.fft.rfft(x.transpose(1, 2), n=self.win_size, dim=-1, norm='ortho')
        bands = self._split_bands(spectrum)
        hidden = self.embedding(self._to_real_imag(bands))

        for layer in self.layers:
            hidden = layer(hidden)

        spectrum_hat = self._restore_spectrum(self.output_projection(hidden))
        x_freq = torch.fft.irfft(spectrum_hat, n=self.win_size, dim=-1, norm='ortho')
        return x_freq.transpose(1, 2)
