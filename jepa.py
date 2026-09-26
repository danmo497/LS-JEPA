"""JEPA Implementation (LeWM + optional LSAD, Long Short-term Action Decoder)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from lsad import (
    LatentDifferenceActionDecoder,
    MultiScaleActionDecoder,
    compute_lsad_action_loss,
    compute_multiscale_action_loss,
)


def detach_clone(v):
    return v.detach().clone() if torch.is_tensor(v) else v


class JEPA(nn.Module):

    def __init__(
        self,
        encoder,
        predictor,
        action_encoder,
        projector=None,
        pred_proj=None,
        lsad: LatentDifferenceActionDecoder | MultiScaleActionDecoder | None = None,
        ldad: LatentDifferenceActionDecoder | MultiScaleActionDecoder | None = None,
        predict_delta: bool = False,
    ):
        super().__init__()

        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.projector = projector or nn.Identity()
        self.pred_proj = pred_proj or nn.Identity()
        # `ldad=` keeps older Hydra / checkpoint configs working.
        self.lsad = lsad if lsad is not None else ldad
        # DTWM delta_only: predictor outputs Δz; next latent is z + Δz.
        self.predict_delta = bool(predict_delta)

    def encode(self, info):
        """Encode observations and actions into embeddings.
        info: dict with pixels and action keys

        Encoder output after CLS + projector: emb (B, T, D).
        """

        pixels = info['pixels'].float()
        b = pixels.size(0)
        pixels = rearrange(pixels, "b t ... -> (b t) ...") # flatten for encoding
        output = self.encoder(pixels, interpolate_pos_encoding=True)
        pixels_emb = output.last_hidden_state[:, 0]  # cls token
        emb = self.projector(pixels_emb)
        info["emb"] = rearrange(emb, "(b t) d -> b t d", b=b)

        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])

        return info

    def predict(self, emb, act_emb):
        """Predict next state embedding
        emb: (B, T, D)
        act_emb: (B, T, A_emb)
        """
        preds = self.predictor(emb, act_emb)
        preds = self.pred_proj(rearrange(preds, "b t d -> (b t) d"))
        preds = rearrange(preds, "(b t) d -> b t d", b=emb.size(0))
        if self.predict_delta:
            preds = preds + emb
        return preds

    def compute_lsad_loss(
        self,
        latents: torch.Tensor,
        actions: torch.Tensor,
        horizon: int,
        input_representation: str = "latent_difference",
        sliding_window: bool = False,
        valid_action_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """LSAD action reconstruction from true latent displacement.

        Args:
            latents: (B, T, D) shared-encoder embeddings (no stop-grad).
            actions: (B, T_a, A) batch actions (pipeline-normalized if any).
            horizon: Action decoding horizon H (paper: 5).
            valid_action_mask: (B, T_a) bool; invalid / NaN steps excluded
                from LSAD supervision (never treated as zero-action targets).

        Returns:
            Dict including loss_action, pred_actions, target_actions, delta_z.
        """
        if self.lsad is None:
            raise RuntimeError(
                "compute_lsad_loss called but JEPA.lsad is None. "
                "Enable lsad in the model config."
            )
        return compute_lsad_action_loss(
            lsad=self.lsad,
            latents=latents,
            actions=actions,
            horizon=horizon,
            input_representation=input_representation,
            sliding_window=sliding_window,
            valid_action_mask=valid_action_mask,
        )

    def compute_multiscale_action_loss(
        self,
        latents: torch.Tensor,
        actions: torch.Tensor,
        long_horizon: int = 5,
        long_sliding_window: bool = True,
        valid_action_mask: torch.Tensor | None = None,
        detach_long_encoder: bool = False,
    ) -> dict[str, torch.Tensor]:
        if not isinstance(self.lsad, MultiScaleActionDecoder):
            raise RuntimeError(
                "fast_multiscale_jepa requires MultiScaleActionDecoder; "
                f"got {type(self.lsad).__name__}. "
                "Check config/train/model/fast_multiscale_jepa.yaml "
                "lsad._target_=lsad.MultiScaleActionDecoder and re-sync jepa.py."
            )
        return compute_multiscale_action_loss(
            decoder=self.lsad,
            latents=latents,
            actions=actions,
            long_horizon=long_horizon,
            long_sliding_window=long_sliding_window,
            valid_action_mask=valid_action_mask,
            detach_long_encoder=detach_long_encoder,
        )

    def load_state_dict(self, state_dict: dict[str, Any], strict: bool = True):
        """Load weights with Delta-JEPA / LeWM checkpoint compatibility.

        - Missing ``ldad.*`` keys (LeWM -> Delta-JEPA): LSAD stays randomly
          initialized; reported via return value / warning.
        - Unexpected ``ldad.*`` keys (Delta-JEPA -> model without LSAD): ignored
          when those are the only unexpected keys.
        - Any other missing/unexpected keys still respect ``strict``.
        """
        remapped = {}
        for key, value in state_dict.items():
            if key.startswith("ldad."):
                remapped["lsad." + key[5:]] = value
            elif key == "ldad":
                remapped["lsad"] = value
            else:
                remapped[key] = value
        incompatible = super().load_state_dict(remapped, strict=False)
        missing = list(incompatible.missing_keys)
        unexpected = list(incompatible.unexpected_keys)

        def _is_lsad_key(k: str) -> bool:
            return k in {"lsad", "ldad"} or k.startswith("lsad.") or k.startswith("ldad.")

        lsad_missing = [k for k in missing if _is_lsad_key(k)]
        other_missing = [k for k in missing if not _is_lsad_key(k)]
        lsad_unexpected = [k for k in unexpected if _is_lsad_key(k)]
        other_unexpected = [k for k in unexpected if not _is_lsad_key(k)]

        if lsad_missing:
            print(
                f"[JEPA] Loading checkpoint without LSAD weights "
                f"({len(lsad_missing)} missing ldad.* keys); "
                "LSAD remains randomly initialized."
            )
        if lsad_unexpected and self.lsad is None:
            print(
                f"[JEPA] Ignoring {len(lsad_unexpected)} unexpected ldad.* keys "
                "(model has no LSAD)."
            )

        if strict and (other_missing or other_unexpected):
            raise RuntimeError(
                "Error(s) in loading state_dict for JEPA:\n\t"
                f"Missing keys: {other_missing}\n\t"
                f"Unexpected keys: {other_unexpected}"
            )

        return incompatible

    ####################
    ## Inference only ##
    ####################

    def rollout(self, info, action_sequence, history_size: int = 3):
        """Rollout the model given an initial info dict and action sequence.
        pixels: (B, S, T, C, H, W)
        action_sequence: (B, S, T, action_dim)
         - S is the number of action plan samples
         - T is the time horizon
        """

        assert "pixels" in info, "pixels not in info_dict"
        H = info["pixels"].size(2)
        B, S, T = action_sequence.shape[:3]
        act_0, act_future = torch.split(action_sequence, [H, T - H], dim=2)
        info["action"] = act_0
        n_steps = T - H

        # copy and encode initial info dict
        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        _init = self.encode(_init)
        emb = info["emb"] = _init["emb"].unsqueeze(1).expand(B, S, -1, -1)
        _init = {k: detach_clone(v) for k, v in _init.items()}

        # flatten batch and sample dimensions for rollout
        emb = rearrange(emb, "b s ... -> (b s) ...").clone()
        act = rearrange(act_0, "b s ... -> (b s) ...")
        act_future = rearrange(act_future, "b s ... -> (b s) ...")

        # rollout predictor autoregressively for n_steps
        HS = history_size
        for t in range(n_steps):
            act_emb = self.action_encoder(act)
            emb_trunc = emb[:, -HS:]  # (BS, HS, D)
            act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
            pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]  # (BS, 1, D)
            emb = torch.cat([emb, pred_emb], dim=1)  # (BS, T+1, D)

            next_act = act_future[:, t : t + 1, :]  # (BS, 1, action_dim)
            act = torch.cat([act, next_act], dim=1)  # (BS, T+1, action_dim)

        # predict the last state
        act_emb = self.action_encoder(act)  # (BS, T, A_emb)
        emb_trunc = emb[:, -HS:]  # (BS, HS, D)
        act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
        pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]  # (BS, 1, D)
        emb = torch.cat([emb, pred_emb], dim=1)

        # unflatten batch and sample dimensions
        pred_rollout = rearrange(emb, "(b s) ... -> b s ...", b=B, s=S)
        info["predicted_emb"] = pred_rollout

        return info

    def criterion(self, info_dict: dict):
        """Compute the cost between predicted embeddings and goal embeddings."""
        pred_emb = info_dict["predicted_emb"]  # (B,S, T-1, dim)
        goal_emb = info_dict["goal_emb"]  # (B, S, T, dim)

        goal_emb = goal_emb[..., -1:, :].expand_as(pred_emb)

        # return last-step cost per action candidate
        cost = F.mse_loss(
            pred_emb[..., -1:, :],
            goal_emb[..., -1:, :].detach(),
            reduction="none",
        ).sum(dim=tuple(range(2, pred_emb.ndim)))  # (B, S)

        return cost

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor):
        """ Compute the cost of action candidates given an info dict with goal and initial state."""

        assert "goal" in info_dict, "goal not in info_dict"

        device = next(self.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]

        for k in info_dict:
            if k.startswith("goal_"):
                goal[k[len("goal_") :]] = goal.pop(k)

        goal.pop("action")
        goal = self.encode(goal)

        info_dict["goal_emb"] = goal["emb"]
        info_dict = self.rollout(info_dict, action_candidates)

        cost = self.criterion(info_dict)

        return cost
