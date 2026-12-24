"""Gated delta rule (Surya 2.5's linear attention) written for Apple's GPU.

18 of the 24 language layers use linear attention. The fast kernels for it are CUDA only, so on a Mac
transformers runs a PyTorch version that calls `torch.linalg.solve_triangular` on hundreds of small
64x64 systems per layer. Metal has no good batched triangular solver, but it is very good at batched
matrix products, so here the triangular matrix is inverted with matrix products only: the 1x1 diagonal
blocks are known, and pairs of blocks are merged 1 -> 2 -> 4 -> ... -> 64 (6 rounds).

It is the same algebra: tests/test_kernel.py compares outputs and gradients with transformers' version.
`./mon bench` times both on the machine and `kernel = "auto"` uses the faster one.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import transformers.models.qwen3_5.modeling_qwen3_5 as qwen

CHUNK = 64
_original = qwen.torch_chunk_gated_delta_rule


def invert_unit_lower(m: torch.Tensor) -> torch.Tensor:
    """Inverse of unit lower-triangular matrices (..., n, n), n a power of two.

    The diagonal and upper part of `m` are ignored. For a merged block
        [A 0]^-1   [ A^-1            0   ]
        [C B]    = [-B^-1 C A^-1   B^-1 ]
    which is as stable as forward substitution.
    """
    n = m.shape[-1]
    batch = m.shape[:-2]
    inv = torch.ones(*batch, n, 1, 1, dtype=m.dtype, device=m.device)
    s = 1
    while s < n:
        pairs = n // (2 * s)
        # C blocks: rows [2ks+s, 2ks+2s), columns [2ks, 2ks+s)
        blocks = m.reshape(*batch, pairs, 2 * s, pairs, 2 * s)
        c = torch.diagonal(blocks, dim1=-4, dim2=-2).movedim(-1, -3)[..., s:, :s]
        a_inv, b_inv = inv[..., 0::2, :, :], inv[..., 1::2, :, :]
        low = -(b_inv @ c @ a_inv)
        top = torch.cat([a_inv, torch.zeros_like(a_inv)], dim=-1)
        inv = torch.cat([top, torch.cat([low, b_inv], dim=-1)], dim=-2)
        s *= 2
    return inv.squeeze(-3)


def chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=CHUNK, initial_state=None,
                           output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs):
    """Drop-in replacement for transformers' torch_chunk_gated_delta_rule (same arguments and result)."""
    dtype_in, seq_len = query.dtype, query.shape[1]
    q, k, v, beta, g = (x.transpose(1, 2).float() for x in (query, key, value, beta, g))  # [B, H, T, ...]
    if use_qk_l2norm_in_kernel:
        q, k = qwen.l2norm(q, dim=-1, eps=1e-6), qwen.l2norm(k, dim=-1, eps=1e-6)
    q = q * q.shape[-1] ** -0.5

    pad = -seq_len % chunk_size
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        beta, g = F.pad(beta, (0, pad)), F.pad(g, (0, pad))
    q, k, v = (x.unflatten(2, (-1, chunk_size)) for x in (q, k, v))  # [B, H, chunks, C, D]
    beta, g = beta.unflatten(2, (-1, chunk_size)), g.unflatten(2, (-1, chunk_size))

    cum = g.cumsum(-1)
    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)
    decay = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()
    kt = k.transpose(-1, -2)
    k_beta = k * beta.unsqueeze(-1)
    inv = invert_unit_lower((k_beta @ kt) * decay)
    new_v = inv @ (v * beta.unsqueeze(-1))
    k_read = inv @ (k_beta * cum.exp().unsqueeze(-1))
    intra = (q @ kt) * decay

    q = q * cum.exp().unsqueeze(-1)
    kt = (k * (cum[..., -1:] - cum).exp().unsqueeze(-1)).transpose(-1, -2)
    chunk_decay = cum[..., -1].exp()[..., None, None]

    n_chunks = q.shape[2]
    q, kt, new_v, k_read, intra, chunk_decay = (x.unbind(2) for x in (q, kt, new_v, k_read, intra, chunk_decay))
    state = None if initial_state is None else initial_state.to(new_v[0])
    outs = []
    for i in range(n_chunks):
        if state is None:  # empty memory: nothing to read or decay
            u = new_v[i]
            outs.append(intra[i] @ u)
            state = kt[i] @ u
        else:
            u = new_v[i] - k_read[i] @ state
            outs.append(q[i] @ state + intra[i] @ u)
            state = state * chunk_decay[i] + kt[i] @ u
    out = torch.cat(outs, dim=2)[:, :, :seq_len].transpose(1, 2).to(dtype_in).contiguous()
    return out, (state if output_final_state else None)


def use(name: str):
    """Select the implementation for every linear-attention layer: "matmul" (this file) or "torch"."""
    if name not in ("matmul", "torch"):
        raise ValueError(f"kernel must be 'matmul' or 'torch', not {name!r}")
    qwen.torch_chunk_gated_delta_rule = chunk_gated_delta_rule if name == "matmul" else _original
