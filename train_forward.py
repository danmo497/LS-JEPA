"""Training forward functions for LeWM and Delta-JEPA.

Separated from train.py so unit tests can import without Hydra / dataset deps.
"""

from __future__ import annotations

import torch

from lsad import count_lsad_windows


def _is_config(obj) -> bool:
    """Duck-type OmegaConf nodes without hard-depending on omegaconf at import."""
    try:
        from omegaconf import OmegaConf

        return OmegaConf.is_config(obj)
    except Exception:
        return False


def _method_name(cfg) -> str:
    method = cfg.get("method", None) if hasattr(cfg, "get") else getattr(cfg, "method", None)
    if method is None:
        return "lewm"
    if _is_config(method):
        return str(method.get("name", "lewm"))
    if hasattr(method, "name"):
        return str(method.name)
    return str(method)


# Alias keeps checkpoint/run names distinct from the original fast_multiscale_jepa.
FAST_MULTISCALE_METHODS = frozenset(
    {
        "fast_multiscale_jepa",
        "new_fast_multiscale_jepa",
        "new_fast_multiscale_jepa_la5",
        "new_fast_multiscale_jepa_no_lp",
        "new_fast_multiscale_jepa_no_la",
        "new_fast_multiscale_jepa_short_only",
        "fast_multiscale_jepa_reacher_short_only",
        "new_fast_multiscale_jepa_sigreg",
        "new_fast_multiscale_jepa_sigreg_flat1ep",
        "new_fast_multiscale_jepa_flat1ep",
        "new_fast_multiscale_jepa_endpoint_concat",
    }
)


def is_fast_multiscale(method: str) -> bool:
    return method in FAST_MULTISCALE_METHODS


def sigreg_loss_weight(cfg) -> float:
    loss_cfg = _cfg_get(cfg, "loss", None)
    if loss_cfg is None:
        return 0.0
    sig_cfg = _cfg_get(loss_cfg, "sigreg", None)
    if sig_cfg is None:
        return 0.0
    return float(_lsad_flag(sig_cfg, "weight", 0.0))


def use_sigreg_in_training(method: str, cfg) -> bool:
    if method == "lewm":
        return True
    return is_fast_multiscale(method) and sigreg_loss_weight(cfg) > 0.0


def _cfg_get(cfg, key, default=None):
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _lsad_flag(lsad_cfg, key: str, default=None):
    if lsad_cfg is None:
        return default
    if hasattr(lsad_cfg, "get"):
        return lsad_cfg.get(key, default)
    return getattr(lsad_cfg, key, default)


def loss_curriculum_mode(loss_cfg) -> str:
    """``progressive`` (default) or ``flat`` (full four-loss weights from epoch 1)."""
    mode = _cfg_get(loss_cfg, "curriculum", "progressive")
    if mode is None:
        return "progressive"
    return str(mode).strip().lower()


def fast_curriculum_weights(epoch_index: int, loss_cfg):
    """Ten-epoch curriculum; ``epoch_index`` follows Lightning's zero base."""
    epoch = int(epoch_index) + 1
    short_pw = float(_cfg_get(loss_cfg, "short_prediction_weight", 1.0))
    short_aw = float(_cfg_get(loss_cfg, "short_action_weight", 10.0))
    long_pw = float(_cfg_get(loss_cfg, "long_prediction_weight", 1.0))
    long_aw = float(_cfg_get(loss_cfg, "long_action_weight", 2.0))
    if loss_curriculum_mode(loss_cfg) == "flat":
        return short_pw, short_aw, long_pw, long_aw, False
    if epoch == 1:
        return short_pw, short_aw, 0.0, 0.0, False
    if epoch == 2:
        return short_pw, short_aw, 0.5 * long_pw, 0.5 * long_aw, True
    if epoch == 3:
        return short_pw, short_aw, long_pw, 0.5 * long_aw, False
    return short_pw, short_aw, long_pw, long_aw, False


def _long_rollout_loss(model, emb, act_emb, history_size):
    """Autoregressive multi-step latent prediction over the clip tail."""
    if emb.size(1) <= history_size:
        return emb.new_zeros(())
    latent_history = emb[:, :history_size]
    action_history = act_emb[:, :history_size]
    losses = []
    for target_idx in range(history_size, emb.size(1)):
        pred = model.predict(
            latent_history[:, -history_size:],
            action_history[:, -history_size:],
        )[:, -1:]
        losses.append((pred - emb[:, target_idx:target_idx + 1]).pow(2).mean())
        latent_history = torch.cat([latent_history, pred], dim=1)
        if target_idx < act_emb.size(1):
            action_history = torch.cat(
                [action_history, act_emb[:, target_idx:target_idx + 1]], dim=1
            )
    return torch.stack(losses).mean()


def validate_method_lsad_config(cfg, model=None) -> str:
    """Enforce method ↔ LSAD consistency. Returns method name."""
    method = _method_name(cfg)
    # Prefer attribute access so tests / runtime overrides of cfg.lsad are honored
    # (cfg.get may close over a stale default).
    lsad_cfg = getattr(cfg, "lsad", None)
    if lsad_cfg is None:
        lsad_cfg = _cfg_get(cfg, "lsad", None)
    lsad_enabled = bool(_lsad_flag(lsad_cfg, "enabled", False))

    lsad_methods = {"delta_jepa", *FAST_MULTISCALE_METHODS}
    if method in lsad_methods and not lsad_enabled:
        raise ValueError("method=delta_jepa requires lsad.enabled=true")
    if method == "lewm" and lsad_enabled:
        raise ValueError(
            "method=lewm requires lsad.enabled=false; "
            "use method=delta_jepa to train LSAD"
        )
    if model is not None:
        has_lsad = getattr(model, "lsad", None) is not None
        if method in lsad_methods and not has_lsad:
            raise ValueError(
                "method=delta_jepa requires model.lsad to be instantiated"
            )
        if method == "lewm" and has_lsad:
            raise ValueError(
                "method=lewm must not instantiate LSAD; "
                "use model=lewm (no lsad submodule)"
            )
    return method


def require_explicit_lsad_horizon(lsad_cfg) -> int:
    """Strict Delta-JEPA: horizon must be explicit (paper H=5). Never guess."""
    horizon = _lsad_flag(lsad_cfg, "horizon", None)
    if horizon is None:
        raise ValueError(
            "Strict Delta-JEPA reproduction requires an explicit lsad.horizon; "
            "paper configuration uses H=5."
        )
    return int(horizon)


def lejepa_forward(self, batch, stage, cfg):
    """encode observations, predict next states, compute losses.

    LeWM:      L = L_pred + lambda_SIG * L_SIGReg
    Delta-JEPA: L = L_pred + lambda_act * L_act   (SIGReg not constructed / not called)

    Temporal alignment (official LeWM indexing, preserved):
        history_size = ctx_len = number of context frames fed to the predictor.
        num_preds    = prediction offset (steps ahead); official default is 1.
        For each context index i in [0, ctx_len):
            input  z index     = i
            input  action index = i
            target z index     = i + num_preds   (= i+1 when num_preds=1)
        i.e. (z_t, a_t) → z_{t+1}.

    Official LeWM used ``tgt_emb = emb[:, n_preds:]`` which equals
    ``emb[:, n_preds:n_preds+ctx_len]`` when T == history_size + num_preds.
    With longer Delta-JEPA clips (T=6) we keep the explicit slice so the
    prediction objective stays identical to LeWM and is not diluted by
    unused future frames.
    """

    ctx_len = cfg.history_size
    n_preds = cfg.num_preds
    method = _method_name(cfg)
    lsad_cfg = getattr(cfg, "lsad", None)
    if lsad_cfg is None:
        lsad_cfg = _cfg_get(cfg, "lsad", None)
    lsad_enabled = bool(_lsad_flag(lsad_cfg, "enabled", False))
    use_lsad = lsad_enabled and method in {"delta_jepa", *FAST_MULTISCALE_METHODS}

    # --- Action sanitization -------------------------------------------------
    # Official LeWM replaces NaNs with 0 for the action encoder / predictor.
    # We preserve that baseline behaviour for encode+predict.
    # LSAD must NOT treat those zeros as supervision: filter via mask.
    raw_actions = batch["action"]
    valid_action_mask = torch.isfinite(raw_actions).all(dim=-1)  # (B, T_a)
    safe_actions = torch.nan_to_num(raw_actions, nan=0.0)
    batch["action"] = safe_actions

    output = self.model.encode(batch)

    emb = output["emb"]  # (B, T, D) — CLS-pooled + projector
    act_emb = output["act_emb"]

    ctx_emb = emb[:, :ctx_len]
    ctx_act = act_emb[:, :ctx_len]

    # See docstring: (z_i, a_i) → z_{i+num_preds}; official LeWM alignment.
    tgt_emb = emb[:, n_preds : n_preds + ctx_len]
    pred_emb = self.model.predict(ctx_emb, ctx_act)

    output["pred_loss"] = (pred_emb - tgt_emb).pow(2).mean()
    output["loss_prediction"] = output["pred_loss"]

    if is_fast_multiscale(method) and use_lsad:
        horizon = require_explicit_lsad_horizon(lsad_cfg)
        short_pw, short_aw, long_pw, long_aw, detach_long = (
            fast_curriculum_weights(getattr(self, "current_epoch", 0), cfg.loss)
        )
        multiscale = self.model.compute_multiscale_action_loss(
            latents=emb,
            actions=safe_actions,
            long_horizon=horizon,
            long_sliding_window=bool(
                _lsad_flag(lsad_cfg, "sliding_window", True)
            ),
            valid_action_mask=valid_action_mask,
            detach_long_encoder=detach_long,
        )
        long_pred = _long_rollout_loss(self.model, emb, act_emb, ctx_len)
        output.update(multiscale)
        output["loss_prediction_long"] = long_pred
        output["weight_short_prediction"] = emb.new_tensor(short_pw)
        output["weight_short_action"] = emb.new_tensor(short_aw)
        output["weight_long_prediction"] = emb.new_tensor(long_pw)
        output["weight_long_action"] = emb.new_tensor(long_aw)
        output["detach_long_encoder"] = emb.new_tensor(float(detach_long))
        output["latent_feature_std"] = emb.float().std(dim=(0, 1)).mean()
        output["loss"] = (
            short_pw * output["pred_loss"]
            + short_aw * multiscale["loss_action_short"]
            + long_pw * long_pred
            + long_aw * multiscale["loss_action_long"]
        )
        sig_w = sigreg_loss_weight(cfg)
        if sig_w > 0.0:
            if getattr(self, "sigreg", None) is None:
                raise RuntimeError(
                    "loss.sigreg.weight > 0 but SIGReg module is missing on trainer"
                )
            output["sigreg_loss"] = self.sigreg(emb.transpose(0, 1))
            output["loss"] = output["loss"] + sig_w * output["sigreg_loss"]
        output["loss_total"] = output["loss"]
    elif use_lsad:
        horizon = require_explicit_lsad_horizon(lsad_cfg)
        input_repr = str(
            _lsad_flag(lsad_cfg, "input_representation", "latent_difference")
        )
        sliding = bool(_lsad_flag(lsad_cfg, "sliding_window", False))

        # Never silently reduce horizon.
        if emb.size(1) < horizon + 1:
            raise ValueError(
                f"lsad.horizon={horizon} requires >= {horizon + 1} obs steps, "
                f"got T={emb.size(1)}. Increase data.dataset.num_steps. "
                f"(Horizon is never silently reduced.)"
            )
        if safe_actions.size(1) < horizon:
            raise ValueError(
                f"lsad.horizon={horizon} requires >= {horizon} action steps, "
                f"got T_a={safe_actions.size(1)}. "
                f"(Horizon is never silently reduced.)"
            )

        # One-shot runtime shape log from the real batch (not config assumptions).
        if not getattr(self, "_delta_jepa_shapes_logged", False):
            print(
                "[Delta-JEPA Runtime Shapes] "
                f"observations={tuple(batch['pixels'].shape)}, "
                f"actions={tuple(safe_actions.shape)}, "
                f"latents={tuple(emb.shape)}, "
                f"horizon={horizon}"
            )
            self._delta_jepa_shapes_logged = True

        lsad_out = self.model.compute_lsad_loss(
            latents=emb,
            actions=safe_actions,
            horizon=horizon,
            input_representation=input_repr,
            sliding_window=sliding,
            valid_action_mask=valid_action_mask,
        )
        loss_cfg = cfg.loss
        if hasattr(loss_cfg, "get"):
            act_w = float(loss_cfg.get("action_reconstruction_weight", 10.0))
            pred_w = float(loss_cfg.get("prediction_weight", 1.0))
        else:
            act_w = float(getattr(loss_cfg, "action_reconstruction_weight", 10.0))
            pred_w = float(getattr(loss_cfg, "prediction_weight", 1.0))

        output["loss_action"] = lsad_out["loss_action"]
        output["action_loss"] = lsad_out["loss_action"]
        output["delta_z_norm_mean"] = lsad_out["delta_z_norm_mean"]
        output["delta_z_norm_std"] = lsad_out["delta_z_norm_std"]
        output["pred_action_mse"] = lsad_out["pred_action_mse"]
        output["pred_action_norm"] = lsad_out["pred_action_norm"]
        output["target_action_norm"] = lsad_out["target_action_norm"]
        output["loss"] = pred_w * output["pred_loss"] + act_w * output["loss_action"]
        output["loss_total"] = output["loss"]
        # Do not evaluate SIGReg under Delta-JEPA.
    else:
        # LeWM baseline: prediction + SIGReg
        if getattr(self, "sigreg", None) is None:
            raise RuntimeError("LeWM requires SIGReg")
        lambd = float(cfg.loss.sigreg.weight)
        output["sigreg_loss"] = self.sigreg(emb.transpose(0, 1))
        output["loss"] = output["pred_loss"] + lambd * output["sigreg_loss"]
        output["loss_total"] = output["loss"]

    losses_dict = {
        f"{stage}/{k}": v.detach()
        for k, v in output.items()
        if (
            "loss" in k
            or k.endswith("_norm")
            or k.endswith("_mean")
            or k.endswith("_std")
            or k.endswith("_mse")
            or k.startswith("weight_")
            or k in {"detach_long_encoder", "latent_feature_std"}
        )
        and torch.is_tensor(v)
    }
    # Epoch aggregation feeds FourLossCurveCallback; step logging remains useful
    # for debugging the compressed ten-epoch curriculum.
    self.log_dict(
        losses_dict, on_step=True, on_epoch=True, sync_dist=True
    )
    return output


def print_ls_jepa_startup_audit(cfg, model, frameskip: int, grouped_action_dim: int):
    """Print one-shot Delta-JEPA configuration audit (not per-step)."""
    lsad_cfg = _cfg_get(cfg, "lsad", None)
    horizon = require_explicit_lsad_horizon(lsad_cfg)
    sliding = bool(_lsad_flag(lsad_cfg, "sliding_window", False))
    obs_steps = int(cfg.data.dataset.num_steps)
    # Actions share num_steps in the LeWM dataset reader.
    act_steps = obs_steps
    n_geom = count_lsad_windows(obs_steps, act_steps, horizon)
    n_used = n_geom if sliding else (1 if n_geom >= 1 else 0)

    lsad = model.lsad
    print("[Delta-JEPA Configuration]")
    print(f"encoder: {type(model.encoder)}")
    print(f"predictor: {type(model.predictor)}")
    print(f"latent_dim: {cfg.embed_dim}")
    print(f"raw_action_dim: {grouped_action_dim // max(frameskip, 1)}")
    print(f"frameskip: {frameskip}")
    print(f"grouped_action_dim: {grouped_action_dim}")
    print(f"observation_steps (config expected): {obs_steps}")
    print(f"action_steps (config expected; confirm on first batch): {act_steps}")
    print(f"lsad_horizon: {horizon}")
    print(f"lsad_layers: {len(lsad.layers) if lsad.layers is not None else 0}")
    print(f"lsad_heads: {lsad.num_heads}")
    print(f"lsad_head_dim: {lsad.model_dim // lsad.num_heads}")
    print(f"lsad_model_dim: {lsad.model_dim}")
    print(f"lsad_ffn_dim: {getattr(cfg.model.lsad, 'ffn_dim', 512)}")
    print(f"lsad_causal: {lsad.causal}")
    print(f"adaln_init_std: {getattr(lsad, 'adaln_init_std', 'n/a')}")
    print(
        f"input_representation: "
        f"{_lsad_flag(lsad_cfg, 'input_representation', 'latent_difference')}"
    )
    act_w = float(_cfg_get(cfg.loss, "action_reconstruction_weight", 10.0))
    if hasattr(cfg.loss, "get"):
        act_w = float(cfg.loss.get("action_reconstruction_weight", 10.0))
    print(f"action_weight: {act_w}")
    print("sigreg_active: false")
    print(f"sliding_window: {sliding}")
    print(f"[Delta-JEPA] observation_steps={obs_steps}")
    print(f"[Delta-JEPA] action_steps={act_steps}")
    print(f"[Delta-JEPA] horizon={horizon}")
    print(f"[Delta-JEPA] sliding_window={sliding}")
    print(f"[Delta-JEPA] windows_per_sample={n_used} (geometry={n_geom})")
