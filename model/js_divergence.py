import torch


def js_divergence(p, q, eps=1e-8):
    """Head-averaged symmetric Jensen-Shannon divergence per query position.

    Args:
        p, q: Attention distributions of shape [batch, heads, query_len, key_len].
        eps: Numerical clamping floor before row renormalization.
    """
    if p.shape != q.shape or p.ndim != 4:
        raise ValueError(
            f'Attention tensors must match shape [B, H, L, S], got {p.shape} and {q.shape}'
        )
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    p = p / p.sum(dim=-1, keepdim=True)
    q = q / q.sum(dim=-1, keepdim=True)
    midpoint = 0.5 * (p + q)
    kl_p = (p * (p.log() - midpoint.log())).sum(dim=-1)
    kl_q = (q * (q.log() - midpoint.log())).sum(dim=-1)
    return (0.5 * (kl_p + kl_q)).mean(dim=1)
