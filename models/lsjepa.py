"""LS-JEPA prediction branch over the fused multi-view latent representation.

Expects fused latent features (B, D) from the LS-JEPA encoder/views and
action chunks (B, 16, 7).  Provides:
  * action-conditioned AR latent rollout (two-frame history + AdaLN-zero),
  * multi-scale latent-difference inverse dynamics (LSAD) as an auxiliary head.
"""
from __future__ import annotations

import torch
from torch import nn

from models.lsjepa_module import ARPredictor
from models.lsad import MultiScaleActionDecoder


class LSJEPABranch(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        action_dim: int = 7,
        action_subchunk: int = 4,
        num_subchunks: int = 4,
        predictor_depth: int = 4,
        predictor_heads: int = 8,
        predictor_dim_head: int = 64,
        predictor_mlp_dim: int = 1024,
        predictor_dropout: float = 0.0,
        lsad_layers: int = 2,
        lsad_heads: int = 8,
        lsad_model_dim: int = 512,
        lsad_ffn_dim: int = 512,
        lsad_dropout: float = 0.0,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.action_subchunk = int(action_subchunk)
        self.num_subchunks = int(num_subchunks)
        if self.action_subchunk * self.num_subchunks != 16:
            raise ValueError("LSJEPA branch expects a 16-step action chunk")
        sub_dim = self.action_subchunk * self.action_dim
        self.action_embed = nn.Sequential(
            nn.Linear(sub_dim, self.latent_dim),
            nn.GELU(),
            nn.Linear(self.latent_dim, self.latent_dim),
        )
        self.predictor = ARPredictor(
            num_frames=2,
            depth=int(predictor_depth),
            heads=int(predictor_heads),
            mlp_dim=int(predictor_mlp_dim),
            input_dim=self.latent_dim,
            hidden_dim=self.latent_dim,
            output_dim=self.latent_dim,
            dim_head=int(predictor_dim_head),
            dropout=float(predictor_dropout),
            emb_dropout=0.0,
        )
        self.lsad = MultiScaleActionDecoder(
            latent_dim=self.latent_dim,
            action_dim=sub_dim,
            max_action_horizon=self.num_subchunks,
            num_layers=int(lsad_layers),
            num_heads=int(lsad_heads),
            model_dim=int(lsad_model_dim),
            ffn_dim=int(lsad_ffn_dim),
            dropout=float(lsad_dropout),
        )

    def _subchunks(self, actions: torch.Tensor) -> torch.Tensor:
        b = actions.shape[0]
        return actions.reshape(b, self.num_subchunks, self.action_subchunk * self.action_dim)

    def predict_rollout(self, features_t, prev_features, actions):
        """Action-conditioned latent rollout: z_t -> ... -> z_{t+16} (last step).

        LS-JEPA-style temporal factorization: four 4-step sub-chunks are fed
        back as predicted latents; the final prediction is matched to the
        encoded future observation (no teacher forcing on latents).
        """
        sub_actions = self._subchunks(actions.float())
        act_emb = self.action_embed(sub_actions)
        z_t = features_t.float()
        z_prev = z_t if prev_features is None else prev_features.float()
        if z_prev.ndim == 3:
            z_prev = z_prev.reshape(z_prev.shape[0], -1)
        hist_z = torch.stack([z_prev, z_t], dim=1)
        hist_a = torch.stack([act_emb[:, 0], act_emb[:, 0]], dim=1)
        pred = z_t
        for step in range(self.num_subchunks):
            pred = self.predictor(hist_z, hist_a)[:, -1:]
            if step + 1 == self.num_subchunks:
                break
            hist_z = torch.cat([hist_z[:, 1:], pred], dim=1)
            nxt = act_emb[:, min(step + 1, self.num_subchunks - 1):min(step + 1, self.num_subchunks - 1) + 1]
            hist_a = torch.cat([hist_a[:, 1:], nxt], dim=1)
        return pred[:, -1].to(features_t.dtype)

    def inverse_actions(self, features_t, features_future):
        """LSAD: decode the 16-step action chunk from delta_z = z_{t+16} - z_t."""
        delta = (features_future.float() - features_t.float())
        return self.lsad(delta, horizon=self.num_subchunks)
