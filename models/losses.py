import torch
import torch.nn.functional as F


def elementwise_loss(prediction, target, loss_type):
    prediction = prediction.float()
    target = target.float()
    if loss_type == "l1":
        return F.l1_loss(prediction, target, reduction="none")
    if loss_type in ("l2", "mse"):
        return F.mse_loss(prediction, target, reduction="none")
    raise ValueError(f"Unsupported regression loss: {loss_type}")


def action_regression_loss(prediction, target, mask, loss_type, use_action_mask):
    per_timestep = elementwise_loss(prediction, target, loss_type).mean(dim=2)
    if use_action_mask:
        mask = mask.float()
        return (per_timestep * mask).sum() / mask.sum().clamp_min(1.0)
    return per_timestep.mean()


def feature_regression_loss(prediction, target, mask, loss_type):
    per_sample = elementwise_loss(prediction, target, loss_type).mean(dim=1)
    mask = mask.float()
    return (per_sample * mask).sum() / mask.sum().clamp_min(1.0)


def jepa_action_loss(model, batch, config, distill_target=None):
    """Main LS-JEPA training loss.

    Returns (total_loss, info). The active loss terms for the main-result
    config are:
        total_loss = current_action_loss              (lambda = 1.0)
                   + lambda_pred  * ls_pred_loss      (AR latent rollout)
                   + lambda_lsad  * lsad_action_loss  (LSAD inverse dynamics)
    """
    device = model.action_min.device
    pixel_values = batch["pixel_values"].to(device, non_blocking=True)
    future_pixel_values = batch["future_pixel_values"].to(device, non_blocking=True)
    state = future_state = None
    if model.use_proprio:
        state = batch["state"].to(device, non_blocking=True)
        future_state = batch["future_state"].to(device, non_blocking=True)
    task_ids = batch["task_id"].to(device, non_blocking=True)
    actions = model.normalize_action(batch["action_sequence"].to(device))
    depth = batch.get("depth")
    future_depth = batch.get("future_depth")
    if depth is not None:
        depth = depth.to(device, non_blocking=True)
    if future_depth is not None:
        future_depth = future_depth.to(device, non_blocking=True)

    spatial_t = None
    if getattr(model, "cross_view_enabled", False):
        features_t, spatial_t = model.encode_with_spatial(pixel_values, depth)
    else:
        features_t = model.encode(pixel_values, depth)

    # --- Cross-view fusion: fuse agentview with the wrist features ----------
    av_code = None
    if getattr(model, "cross_view_enabled", False):
        agent_pixels = batch.get("agent_pixel_values")
        if agent_pixels is not None:
            agent_depth = batch.get("agent_depth")
            if agent_depth is not None:
                agent_depth = agent_depth.to(device, non_blocking=True)
            features_t, spatial_t, av_code = model.fuse_agentview(
                features_t, spatial_t, agent_pixels.to(device, non_blocking=True),
                agent_depth=agent_depth,
            )

    features_future = model.encode(future_pixel_values, future_depth)
    next_actions = model.normalize_action(batch["next_action_sequence"].to(device))
    predictions_t = model.predict(features_t, state, task_ids, actions)
    next_action_prediction = model.predict_action(features_future, future_state, task_ids)

    loss_type = config.training.action_loss
    use_action_mask = config.training.get("use_action_mask", True)
    current_action_loss = action_regression_loss(
        predictions_t["action"], actions, batch["action_mask"].to(device),
        loss_type, use_action_mask,
    )
    next_action_loss = action_regression_loss(
        next_action_prediction, next_actions, batch["next_action_mask"].to(device),
        loss_type, use_action_mask,
    )
    future_feature_loss = feature_regression_loss(
        predictions_t["future_features"],
        features_future,
        batch["future_observation_mask"].to(device),
        config.training.future_feature_loss,
    )
    total_loss = (
        current_action_loss
        + config.training.lambda_next_action * next_action_loss
        + config.training.lambda_future_feature * future_feature_loss
    )
    info = {
        "current_action_loss": current_action_loss.detach(),
        "next_action_loss": next_action_loss.detach(),
        "future_feature_loss": future_feature_loss.detach(),
    }
    if distill_target is not None:
        lambda_distill = float(config.training.get("lambda_distill", 1.0))
        distill_loss = F.l1_loss(
            predictions_t["action"].float(), distill_target.float()
        )
        total_loss = total_loss + lambda_distill * distill_loss
        info["distill_loss"] = distill_loss.detach()

    # --- LS-JEPA branch: AR latent rollout + LSAD inverse head ---------------
    if getattr(model, "lsjepa_enabled", False):
        lsj_cfg = config.model.get("lsjepa", None) or {}
        lambda_pred = float(lsj_cfg.get("lambda_pred", 0.25))
        lambda_lsad = float(lsj_cfg.get("lambda_lsad", 0.25))
        valid_mask = batch["future_observation_mask"].to(device).float()
        pred_future = model.predict_latent_rollout(features_t, None, actions)
        per_sample = (pred_future.float() - features_future.float()).pow(2).mean(dim=1)
        latent_pred_loss = (per_sample * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)
        sub = int(getattr(model.lsjepa, "action_subchunk", 4))
        steps = int(getattr(model.lsjepa, "num_subchunks", 4))
        bsz = actions.shape[0]
        pred_actions = model.predict_lsad_actions(features_t, features_future).float().reshape(
            bsz, steps, sub, model.action_dim
        )
        target_actions = actions.float().reshape(bsz, steps, sub, model.action_dim)
        action_mask = batch["action_mask"].to(device).float().reshape(bsz, steps, sub)
        per_step = (pred_actions - target_actions).abs().mean(dim=-1)
        lsad_loss = (per_step * action_mask).sum() / action_mask.sum().clamp_min(1.0)
        total_loss = total_loss + lambda_pred * latent_pred_loss + lambda_lsad * lsad_loss
        info["ls_pred_loss"] = latent_pred_loss.detach()
        info["lsad_action_loss"] = lsad_loss.detach()

    return total_loss, info
