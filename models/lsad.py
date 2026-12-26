"""LSAD — Long Short-term Action Decoder.

Reconstructs a continuous action sequence from a latent displacement
``delta_z = z_{t+H} - z_t`` using learnable action queries and self/cross
attention (non-causal Transformer).
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn


class MultiScaleDecoderBlock(nn.Module):
    """Action-query block: self-attn (optional causal) + cross-attn to memory."""

    def __init__(self, dim, heads, ffn_dim, dropout=0.0):
        super().__init__()
        self.self_norm = nn.LayerNorm(dim)
        self.cross_norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.ffn_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim), nn.Dropout(dropout),
        )

    def forward(self, queries, memory, causal: bool = False):
        q = self.self_norm(queries)
        attn_mask = None
        if causal:
            t = q.size(1)
            attn_mask = torch.triu(
                torch.ones(t, t, device=q.device, dtype=torch.bool), diagonal=1
            )
        queries = queries + self.self_attn(
            q, q, q, attn_mask=attn_mask, need_weights=False
        )[0]
        queries = queries + self.cross_attn(
            self.cross_norm(queries),
            self.memory_norm(memory),
            self.memory_norm(memory),
            need_weights=False,
        )[0]
        return queries + self.ffn(self.ffn_norm(queries))


class MultiScaleActionDecoder(nn.Module):
    """LSAD (Long Short-term Action Decoder): shared H=1 / H>1 decoder.

    Default: latent displacement ``z[t+H] - z[t]``.
    ``endpoint_concat``: waypoint pair ``[z[t], z[t+H]]``.
    ``state_delta``: current state plus displacement ``[z[t], z[t+H]-z[t]]``.
    """

    def __init__(
        self, latent_dim, action_dim, max_action_horizon=5, num_layers=3,
        num_heads=8, model_dim=512, ffn_dim=512, dropout=0.0,
        temporal_mask=None,
        input_representation: Literal[
            "latent_difference", "endpoint_concat", "state_delta"
        ] = "latent_difference",
    ):
        super().__init__()
        if model_dim % num_heads:
            raise ValueError("model_dim must be divisible by num_heads")
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.max_action_horizon = max_action_horizon
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.input_representation = input_representation
        self.temporal_mask = False
        self.causal = False
        cond_in_dim = (
            2 * latent_dim
            if input_representation in ("endpoint_concat", "state_delta")
            else latent_dim
        )
        self.delta_projector = nn.Sequential(
            nn.LayerNorm(cond_in_dim), nn.Linear(cond_in_dim, model_dim),
            nn.GELU(), nn.Linear(model_dim, model_dim),
        )
        self.delta_positions = nn.Parameter(
            torch.randn(max_action_horizon, model_dim) * 0.02
        )
        self.action_queries = nn.Parameter(
            torch.randn(max_action_horizon, model_dim) * 0.02
        )
        self.horizon_embedding = nn.Embedding(max_action_horizon + 1, model_dim)
        self.layers = nn.ModuleList([
            MultiScaleDecoderBlock(model_dim, num_heads, ffn_dim, dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(model_dim)
        self.action_head = nn.Linear(model_dim, action_dim)

    def forward(
        self,
        endpoint_delta,
        horizon=None,
        z_start: torch.Tensor | None = None,
        z_end: torch.Tensor | None = None,
    ):
        H = self.max_action_horizon if horizon is None else int(horizon)
        if not 1 <= H <= self.max_action_horizon:
            raise ValueError(f"horizon={H} is unsupported")

        if self.input_representation == "endpoint_concat":
            if z_start is None or z_end is None:
                raise ValueError(
                    "endpoint_concat requires z_start and z_end "
                    "(waypoint pair, not displacement alone)."
                )
            if z_start.ndim != 2 or z_end.ndim != 2:
                raise ValueError("z_start and z_end must have shape (B, D)")
            cond = torch.cat([z_start, z_end], dim=-1)
        elif self.input_representation == "state_delta":
            if z_start is None:
                raise ValueError("state_delta requires z_start (current z_t)")
            if endpoint_delta.ndim != 2 or z_start.ndim != 2:
                raise ValueError("z_start and endpoint_delta must have shape (B, D)")
            cond = torch.cat([z_start, endpoint_delta], dim=-1)
        else:
            if endpoint_delta.ndim != 2:
                raise ValueError("endpoint_delta must have shape (B,D)")
            cond = endpoint_delta

        memory = self.delta_projector(cond).unsqueeze(1)
        memory = memory + self.delta_positions[H - 1].view(1, 1, -1)
        horizon_ids = torch.full(
            (memory.size(0),), H, dtype=torch.long, device=memory.device
        )
        queries = self.action_queries[:H].unsqueeze(0).expand(
            memory.size(0), -1, -1
        )
        queries = queries + self.horizon_embedding(horizon_ids).unsqueeze(1)
        for layer in self.layers:
            queries = layer(queries, memory)
        return self.action_head(self.final_norm(queries))


def decode_lsad_from_endpoints(
    decoder,
    z_start: torch.Tensor,
    z_goal: torch.Tensor,
    horizon: int | None = None,
) -> torch.Tensor:
    """Decode actions using the decoder's configured conditioning mode."""
    rep = getattr(decoder, "input_representation", "latent_difference")
    delta = z_goal - z_start
    if rep == "endpoint_concat":
        return decoder(
            endpoint_delta=delta,
            horizon=horizon,
            z_start=z_start,
            z_end=z_goal,
        )
    return decoder(delta, horizon=horizon)


def _multiscale_windows(
    latents, actions, horizon, valid_action_mask, sliding_window
):
    B, T_latent = latents.shape[:2]
    H = int(horizon)
    n_windows = count_lsad_windows(T_latent, actions.size(1), H)
    if n_windows < 1:
        raise ValueError(f"No action windows available for H={H}")
    starts = range(n_windows) if sliding_window else (0,)
    z_starts, z_ends, targets = [], [], []
    for t in starts:
        z_s = latents[:, t]
        z_e = latents[:, t + H]
        endpoint_delta = z_e - z_s
        valid = (
            valid_action_mask[:, t:t + H].all(dim=-1)
            & torch.isfinite(z_s.reshape(B, -1)).all(dim=-1)
            & torch.isfinite(z_e.reshape(B, -1)).all(dim=-1)
            & torch.isfinite(endpoint_delta.reshape(B, -1)).all(dim=-1)
        )
        if valid.any():
            z_starts.append(z_s[valid])
            z_ends.append(z_e[valid])
            targets.append(actions[valid, t:t + H])
    if not z_starts:
        raise ValueError(f"No valid finite action windows remain for H={H}")
    return torch.cat(z_starts), torch.cat(z_ends), torch.cat(targets)


def count_lsad_windows(T_latent: int, T_action: int, horizon: int) -> int:
    """Number of geometrically valid LSAD start windows."""
    H = int(horizon)
    num_latent_windows = T_latent - H
    num_action_windows = T_action - H + 1
    return max(0, min(num_latent_windows, num_action_windows))


def _decode_multiscale_batch(decoder, z_start, z_end, horizon: int):
    delta = z_end - z_start
    rep = getattr(decoder, "input_representation", "latent_difference")
    if rep == "endpoint_concat":
        return decoder(
            endpoint_delta=delta,
            horizon=horizon,
            z_start=z_start,
            z_end=z_end,
        )
    return decoder(delta, horizon=horizon)


def compute_multiscale_action_loss(
    decoder, latents, actions, long_horizon=5, long_sliding_window=True,
    valid_action_mask=None, detach_long_encoder=False,
):
    """Return H=1/H>1 losses from endpoint pairs (delta or concat)."""
    if valid_action_mask is None:
        valid_action_mask = torch.isfinite(actions).all(dim=-1)
    z_s, z_e, short_target = _multiscale_windows(
        latents, actions, 1, valid_action_mask, True
    )
    long_latents = latents.detach() if detach_long_encoder else latents
    z_sl, z_el, long_target = _multiscale_windows(
        long_latents, actions, long_horizon, valid_action_mask,
        long_sliding_window,
    )
    short_pred = _decode_multiscale_batch(decoder, z_s, z_e, 1)
    long_pred = _decode_multiscale_batch(decoder, z_sl, z_el, long_horizon)
    short_loss = F.mse_loss(short_pred, short_target)
    long_loss = F.mse_loss(long_pred, long_target)
    short_delta = z_e - z_s
    long_delta = z_el - z_sl
    return {
        "loss_action_short": short_loss,
        "loss_action_long": long_loss,
        "pred_action_short_norm": short_pred.norm(dim=-1).mean(),
        "pred_action_long_norm": long_pred.norm(dim=-1).mean(),
        "target_action_norm": long_target.norm(dim=-1).mean(),
        "short_delta_norm_mean": short_delta.norm(dim=-1).mean(),
        "long_delta_norm_mean": long_delta.reshape(long_delta.size(0), -1)
        .norm(dim=-1)
        .mean(),
    }
