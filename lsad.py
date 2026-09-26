"""LSAD — Long Short-term Action Decoder.

Reconstructs a continuous action sequence from a latent displacement
``delta_z = z_{t+H} - z_t`` using learnable action queries and AdaLN
conditioning (non-causal Transformer).

Normalization note
------------------
LeWM's ``ConditionalBlock`` reuses ``Attention`` / ``FeedForward`` that each
contain an extra internal LayerNorm (official LeWM predictor structure —
left unchanged). For LSAD we use a dedicated AdaLN block with a **single**
pre-norm per sub-layer (AdaLN modulate → attn/FFN, no nested LN), which
matches the standard AdaLN-zero formulation described for LSAD.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """AdaLN-zero modulation: x * (1 + scale) + shift."""
    return x * (1 + scale) + shift


class _LSADAttention(nn.Module):
    """Multi-head self-attention without an internal LayerNorm (norm is outside)."""

    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.0):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.dropout = dropout
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor, causal: bool = False) -> torch.Tensor:
        """
        x: (B, H, D)  — already normalized / modulated
        """
        drop = self.dropout if self.training else 0.0
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b t (h d) -> b h t d", h=self.heads) for t in qkv)
        # Paper LSAD: non-causal; never create a causal mask here.
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=drop, is_causal=causal
        )
        out = rearrange(out, "b h t d -> b t (h d)")
        return self.to_out(out)


class _LSADFeedForward(nn.Module):
    """FFN without an internal LayerNorm (norm is outside via AdaLN)."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LSADAdaLNBlock(nn.Module):
    """Non-causal AdaLN Transformer block for LSAD (single pre-norm).

    Unlike LeWM ``ConditionalBlock``, this block does **not** nest a second
    LayerNorm inside attention / FFN.

    Modulation final-layer init
    ---------------------------
    LeWM / DiT AdaLN-zero sets the last Linear to exact zeros, which makes
    gates/shifts/scales identically zero at step 0 so the residual path
    ignores the condition. For Delta-JEPA LSAD we instead use a **small
    nonzero** Gaussian init (default std=1e-3) so latent displacement
    conditions the output from the first forward, and ``loss_action``
    reaches the encoder on the first backward. Bias remains zero.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        dropout: float = 0.0,
        causal: bool = False,
        adaln_init_std: float = 1e-3,
    ):
        super().__init__()
        if adaln_init_std <= 0:
            raise ValueError(
                f"adaln_init_std must be > 0 for LSAD (got {adaln_init_std}); "
                "zero init blocks condition→encoder gradients at step 0."
            )
        self.causal = causal
        self.attn = _LSADAttention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = _LSADFeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True)
        )
        modulation_layer = self.adaLN_modulation[-1]
        nn.init.normal_(modulation_layer.weight, mean=0.0, std=adaln_init_std)
        nn.init.zeros_(modulation_layer.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        x: (B, H, D) action-query tokens
        c: (B, 1, D) or (B, D) latent-displacement condition
        """
        if c.ndim == 2:
            c = c.unsqueeze(1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        x = x + gate_msa * self.attn(
            _modulate(self.norm1(x), shift_msa, scale_msa), causal=self.causal
        )
        x = x + gate_mlp * self.mlp(_modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class LatentDifferenceActionDecoder(nn.Module):
    """LSAD (Long Short-term Action Decoder) from latent displacement via AdaLN.

    Paper defaults: 3-layer non-causal Transformer, 8 heads, head_dim=64
    (model_dim=512), FFN hidden dim 512, learnable action queries, AdaLN
    conditioning on ``z_{t+H} - z_t``.
    """

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        max_action_horizon: int = 5,
        num_layers: int = 3,
        num_heads: int = 8,
        head_dim: int = 64,
        model_dim: int = 512,
        ffn_dim: int = 512,
        dropout: float = 0.0,
        input_representation: Literal[
            "latent_difference", "endpoint_concat"
        ] = "latent_difference",
        decoder_type: Literal["transformer", "mlp"] = "transformer",
        adaln_init_std: float = 1e-3,
    ):
        super().__init__()
        if model_dim != num_heads * head_dim:
            raise ValueError(
                f"model_dim ({model_dim}) must equal num_heads * head_dim "
                f"({num_heads * head_dim})"
            )
        if max_action_horizon < 1:
            raise ValueError("max_action_horizon must be >= 1")
        if adaln_init_std <= 0:
            raise ValueError(
                f"adaln_init_std must be > 0 (got {adaln_init_std}); "
                "strict Delta-JEPA default is 1e-3."
            )

        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.max_action_horizon = max_action_horizon
        self.model_dim = model_dim
        self.input_representation = input_representation
        self.decoder_type = decoder_type
        self.num_heads = num_heads
        self.adaln_init_std = adaln_init_std
        self.causal = False  # paper: non-causal LSAD

        cond_in_dim = (
            2 * latent_dim if input_representation == "endpoint_concat" else latent_dim
        )
        self.delta_projector = nn.Linear(cond_in_dim, model_dim)

        self.token_projector = nn.Linear(latent_dim, model_dim)
        self.token_pool_query = nn.Parameter(torch.randn(1, 1, model_dim) * 0.02)

        self.action_queries = nn.Parameter(torch.randn(max_action_horizon, model_dim))

        if decoder_type == "transformer":
            self.layers = nn.ModuleList(
                [
                    LSADAdaLNBlock(
                        dim=model_dim,
                        heads=num_heads,
                        dim_head=head_dim,
                        mlp_dim=ffn_dim,
                        dropout=dropout,
                        causal=False,
                        adaln_init_std=adaln_init_std,
                    )
                    for _ in range(num_layers)
                ]
            )
            self.final_norm = nn.LayerNorm(model_dim)
        else:
            self.layers = None
            self.final_norm = nn.Identity()
            self.mlp_decoder = nn.Sequential(
                nn.Linear(model_dim, ffn_dim),
                nn.GELU(),
                nn.Linear(ffn_dim, ffn_dim),
                nn.GELU(),
            )

        self.action_head = nn.Linear(model_dim, action_dim)

    def _condition_from_delta(self, delta_z: torch.Tensor) -> torch.Tensor:
        """Map latent displacement to AdaLN condition.

        Args:
            delta_z: (B, D) or (B, N, D)

        Returns:
            condition: (B, 1, model_dim)
        """
        if delta_z.ndim == 2:
            return self.delta_projector(delta_z).unsqueeze(1)

        if delta_z.ndim == 3:
            tokens = self.token_projector(delta_z)
            q = self.token_pool_query.expand(tokens.size(0), -1, -1)
            scale = self.model_dim**-0.5
            attn = torch.softmax(
                torch.matmul(q, tokens.transpose(-2, -1)) * scale, dim=-1
            )
            return torch.matmul(attn, tokens)

        raise ValueError(
            f"delta_z must be (B, D) or (B, N, D), got shape {tuple(delta_z.shape)}"
        )

    def forward(
        self,
        delta_z: torch.Tensor,
        horizon: int | None = None,
        z_start: torch.Tensor | None = None,
        z_end: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode action sequence from latent displacement.

        Returns:
            pred_actions: (B, H, action_dim)
        """
        H = self.max_action_horizon if horizon is None else int(horizon)
        if H < 1:
            raise ValueError(f"horizon must be >= 1, got {H}")
        if H > self.max_action_horizon:
            raise ValueError(
                f"horizon={H} exceeds max_action_horizon={self.max_action_horizon}"
            )

        if self.input_representation == "endpoint_concat":
            if z_start is None or z_end is None:
                raise ValueError(
                    "endpoint_concat requires z_start and z_end "
                    "(do not use predicted displacement)."
                )
            if z_start.ndim == 3:
                z_start = z_start.mean(dim=1)
                z_end = z_end.mean(dim=1)
            cond_in = torch.cat([z_start, z_end], dim=-1)
            condition = self.delta_projector(cond_in).unsqueeze(1)
        else:
            condition = self._condition_from_delta(delta_z)

        B = condition.size(0)
        queries = self.action_queries[:H].unsqueeze(0).expand(B, -1, -1)

        if self.decoder_type == "transformer":
            x = queries
            for block in self.layers:
                x = block(x, condition)
            x = self.final_norm(x)
        else:
            x = queries + condition
            x = self.mlp_decoder(x)

        return self.action_head(x)


def count_lsad_windows(
    T_latent: int, T_action: int, horizon: int
) -> int:
    """Number of geometrically valid LSAD starts.

    Latent endpoint ``z[t+H]`` requires ``t + H <= T_latent - 1``
    ⇒ ``num_latent_windows = T_latent - H``.

    Action target ``actions[t:t+H]`` requires ``t + H <= T_action``
    ⇒ ``num_action_windows = T_action - H + 1``.
    """
    H = int(horizon)
    num_latent_windows = T_latent - H
    num_action_windows = T_action - H + 1
    return max(0, min(num_latent_windows, num_action_windows))


def compute_lsad_action_loss(
    lsad: LatentDifferenceActionDecoder,
    latents: torch.Tensor,
    actions: torch.Tensor,
    horizon: int,
    input_representation: str = "latent_difference",
    sliding_window: bool = False,
    valid_action_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute multi-step LSAD action reconstruction loss with window filtering.

    Uses true encoded endpoints (no detach, no predicted displacement):

        delta_z = latents[:, t + H] - latents[:, t]
        target  = actions[:, t : t + H]

    A window at start ``t`` for batch item ``b`` is kept only when:
      - ``valid_action_mask[b, t:t+H].all()`` (if mask provided), and
      - both latent endpoints are finite.

    Invalid / NaN action windows are **excluded**, never treated as zero actions.

    Args:
        lsad: LSAD module.
        latents: (B, T, D) or (B, T, N, D).
        actions: (B, T_a, A) — may contain zeros from nan_to_num; mask filters.
        horizon: H (must be explicit; never silently reduced).
        valid_action_mask: (B, T_a) bool; True where the step is a valid action.
        sliding_window: If False, only evaluate start t=0 (strict default for
            paper clip T=6, H=5 with one geometric window). If True, all starts.

    Raises:
        ValueError: if geometry cannot support H, or no valid windows remain.
    """
    if latents.ndim not in (3, 4):
        raise ValueError(f"latents must be (B,T,D) or (B,T,N,D), got {latents.shape}")
    if actions.ndim != 3:
        raise ValueError(f"actions must be (B, T_a, A), got {actions.shape}")

    B, T_latent = latents.shape[0], latents.shape[1]
    T_action = actions.shape[1]
    H = int(horizon)

    if H < 1:
        raise ValueError(f"horizon must be >= 1, got {H}")
    if T_latent < H + 1:
        raise ValueError(
            f"LSAD horizon H={H} requires at least H+1={H + 1} latent steps, "
            f"got T_latent={T_latent}. Increase data.dataset.num_steps. "
            f"(Horizon is never silently reduced.)"
        )
    if T_action < H:
        raise ValueError(
            f"LSAD horizon H={H} requires at least H action steps, "
            f"got T_action={T_action}. (Horizon is never silently reduced.)"
        )

    num_windows = count_lsad_windows(T_latent, T_action, H)
    if num_windows < 1:
        raise ValueError(
            f"No geometrically valid LSAD windows for "
            f"T_latent={T_latent}, T_action={T_action}, H={H}"
        )

    starts = list(range(num_windows)) if sliding_window else [0]
    if not sliding_window and 0 >= num_windows:
        raise ValueError(
            f"t=0 is not a valid LSAD start for T_latent={T_latent}, "
            f"T_action={T_action}, H={H}"
        )

    if valid_action_mask is None:
        valid_action_mask = torch.ones(
            B, T_action, dtype=torch.bool, device=actions.device
        )
    else:
        if valid_action_mask.shape != (B, T_action):
            raise ValueError(
                f"valid_action_mask shape {tuple(valid_action_mask.shape)} "
                f"!= expected {(B, T_action)}"
            )

    delta_list: list[torch.Tensor] = []
    target_list: list[torch.Tensor] = []
    z_start_list: list[torch.Tensor] = []
    z_end_list: list[torch.Tensor] = []
    kept = 0

    for t in starts:
        z_s = latents[:, t]
        z_e = latents[:, t + H]
        # Endpoint finite check (flatten token dims if present).
        z_s_ok = torch.isfinite(z_s.reshape(B, -1)).all(dim=-1)
        z_e_ok = torch.isfinite(z_e.reshape(B, -1)).all(dim=-1)
        acts_ok = valid_action_mask[:, t : t + H].all(dim=1)
        keep = z_s_ok & z_e_ok & acts_ok  # (B,)

        if not keep.any():
            continue

        delta_list.append(z_e[keep] - z_s[keep])
        target_list.append(actions[keep, t : t + H])
        z_start_list.append(z_s[keep])
        z_end_list.append(z_e[keep])
        kept += int(keep.sum().item())

    if kept == 0:
        raise ValueError(
            "No valid LSAD windows in this batch after filtering NaN/invalid "
            f"actions and non-finite latent endpoints "
            f"(starts={starts}, H={H}, B={B}). "
            "Invalid transitions must not be supervised as zero actions."
        )

    delta_z = torch.cat(delta_list, dim=0)
    target_actions = torch.cat(target_list, dim=0)
    z_start = torch.cat(z_start_list, dim=0)
    z_end = torch.cat(z_end_list, dim=0)

    if input_representation == "endpoint_concat":
        pred_actions = lsad(
            delta_z=delta_z, horizon=H, z_start=z_start, z_end=z_end
        )
    else:
        pred_actions = lsad(delta_z=delta_z, horizon=H)

    if pred_actions.shape != target_actions.shape:
        raise RuntimeError(
            f"LSAD shape mismatch: pred {pred_actions.shape} vs "
            f"target {target_actions.shape}"
        )

    loss_action = F.mse_loss(pred_actions, target_actions)
    if not torch.isfinite(loss_action):
        raise RuntimeError("LSAD loss_action is non-finite")

    delta_flat = delta_z.reshape(delta_z.size(0), -1)
    delta_norms = delta_flat.norm(dim=-1)

    return {
        "loss_action": loss_action,
        "pred_actions": pred_actions,
        "target_actions": target_actions,
        "delta_z": delta_z,
        "delta_z_norm_mean": delta_norms.mean(),
        "delta_z_norm_std": delta_norms.std(unbiased=False),
        "pred_action_mse": loss_action.detach(),
        "pred_action_norm": pred_actions.reshape(pred_actions.size(0), -1)
        .norm(dim=-1)
        .mean(),
        "target_action_norm": target_actions.reshape(target_actions.size(0), -1)
        .norm(dim=-1)
        .mean(),
        "num_windows_geometry": torch.tensor(num_windows, device=latents.device),
        "num_windows_used": torch.tensor(len(starts), device=latents.device),
        "num_valid_samples": torch.tensor(kept, device=latents.device),
    }


class MultiScaleDecoderBlock(nn.Module):
    """Action-query block with full self- and cross-attention."""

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

    def forward(self, queries, memory):
        q = self.self_norm(queries)
        queries = queries + self.self_attn(q, q, q, need_weights=False)[0]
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
    Alternate (``input_representation=endpoint_concat``): concatenated
    waypoint pair ``[z[t], z[t+H]]`` without forming a displacement.
    """

    def __init__(
        self, latent_dim, action_dim, max_action_horizon=5, num_layers=3,
        num_heads=8, model_dim=512, ffn_dim=512, dropout=0.0,
        temporal_mask=None,
        input_representation: Literal[
            "latent_difference", "endpoint_concat"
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
        # Kept only so checkpoints/configs created before mask removal still
        # instantiate. Its value is intentionally ignored.
        self.temporal_mask = False
        self.causal = False
        cond_in_dim = (
            2 * latent_dim
            if input_representation == "endpoint_concat"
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
