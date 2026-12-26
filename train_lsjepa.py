import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from dataloader.libero_dataset import collate_fn, create_jepa_dataset
from models.losses import jepa_action_loss
from models.policy import create_jepa_model
from utils.training import create_lr_scheduler, save_checkpoint, set_seed, validate_proprio_mode


def get_backbone_unfreeze_epoch(config):
    encoder_config = config.model.vision_encoder
    unfreeze_epoch = encoder_config.get("unfreeze_epoch", 1)
    if type(unfreeze_epoch) is not int or unfreeze_epoch < 1:
        raise ValueError("model.vision_encoder.unfreeze_epoch must be a positive integer")
    if unfreeze_epoch > 1 and not encoder_config.get("pretrained", False):
        raise ValueError("unfreeze_epoch > 1 requires model.vision_encoder.pretrained=true")
    return unfreeze_epoch


def set_backbone_frozen(model, frozen):
    backbone = model.online_encoder.backbone
    for parameter in backbone.parameters():
        parameter.requires_grad = not frozen
    backbone.eval() if frozen else backbone.train()


def get_cross_view_unfreeze_epoch(config):
    cv = config.model.get("cross_view", None) or {}
    if not bool(cv.get("enabled", False)):
        return 1
    value = cv.get("unfreeze_epoch", 1)
    if type(value) is not int or value < 1:
        raise ValueError("model.cross_view.unfreeze_epoch must be a positive integer")
    return value


def set_cross_view_frozen(model, frozen):
    cv = getattr(model, "cross_view", None)
    if cv is None or not hasattr(cv, "agent_encoder"):
        return
    for parameter in cv.agent_encoder.parameters():
        parameter.requires_grad = not frozen
    cv.agent_encoder.eval() if frozen else cv.agent_encoder.train()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="./configs/lsjepa.yaml")
    parser.add_argument("--save_dir", default="./checkpoints")
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--stop_epoch", type=int, default=None)
    parser.add_argument("--max_batches", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--init_from", default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    config = OmegaConf.load(args.config)
    unfreeze_epoch = get_backbone_unfreeze_epoch(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    dataset = create_jepa_dataset(config)
    batch_size = args.batch_size or config.training.batch_size
    num_workers = config.system.num_workers if args.num_workers is None else args.num_workers
    hard_sampling = config.training.get("hard_sampling", None)
    sampler = None
    if hard_sampling is not None and bool(hard_sampling.get("enabled", False)):
        rules = [
            (str(pattern), float(weight))
            for pattern, weight in dict(hard_sampling.get("weights", {})).items()
        ]
        frame_weights = dataset.build_frame_weights(
            default=float(hard_sampling.get("default", 1.0)), rules=rules
        )
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.as_tensor(frame_weights, dtype=torch.double),
            num_samples=len(dataset), replacement=True,
        )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=config.system.pin_memory,
        drop_last=True,
        collate_fn=collate_fn,
        persistent_workers=num_workers > 0 and config.system.get("persistent_workers", True),
        prefetch_factor=config.system.get("prefetch_factor", 4) if num_workers > 0 else None,
    )
    model = create_jepa_model(config, dataset.task_names, config.dataset.norm_stats_path)
    model.to(device=device, dtype=torch.float32)
    if args.init_from:
        init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        if list(init_ckpt.get("task_names", list(dataset.task_names))) != list(dataset.task_names):
            raise ValueError("init_from checkpoint task_names do not match the dataset")
        init_sd = {k: v for k, v in init_ckpt["model_state_dict"].items()
                   if k in model.state_dict() and model.state_dict()[k].shape == v.shape}
        missing, unexpected = model.load_state_dict(init_sd, strict=False)
        print(f"init_from={args.init_from} loaded={len(init_sd)} missing={len(missing)} unexpected={len(unexpected)}")
    distill_config = config.training.get("distill", None)
    teacher_models = []
    if distill_config is not None and bool(distill_config.get("enabled", False)):
        for teacher_path in list(distill_config.get("checkpoints", [])):
            teacher_ckpt = torch.load(str(teacher_path), map_location="cpu", weights_only=False)
            teacher = create_jepa_model(
                config, list(teacher_ckpt["task_names"]), config.dataset.norm_stats_path
            )
            teacher.load_state_dict(teacher_ckpt["model_state_dict"])
            teacher.to(device=device, dtype=torch.float32)
            teacher.eval()
            for parameter in teacher.parameters():
                parameter.requires_grad_(False)
            teacher_models.append(teacher)
        if not teacher_models:
            raise ValueError("training.distill.enabled requires at least one checkpoint")
    model.train()
    action_module_names = ["action_mlp", "action_output_norm", "action_output"]
    action_parameters = [
        parameter
        for module_name in action_module_names
        for parameter in getattr(model, module_name).parameters()
        if parameter.requires_grad
    ]
    future_module_names = [
        "future_action_projection",
        "future_feature_mlp",
        "future_feature_output_norm",
        "future_feature_output",
    ]
    future_feature_parameters = [
        parameter
        for module_name in future_module_names
        for parameter in getattr(model, module_name).parameters()
        if parameter.requires_grad
    ]
    cross_view_parameters = []
    cv_module = getattr(model, "cross_view", None)
    if cv_module is not None:
        cross_view_parameters = [p for p in cv_module.parameters() if p.requires_grad]
    lsjepa_parameters = []
    if getattr(model, "lsjepa_enabled", False):
        lsjepa_parameters = [p for p in model.lsjepa.parameters() if p.requires_grad]
    head_parameter_ids = {
        id(parameter) for parameter in action_parameters + future_feature_parameters
        + cross_view_parameters + lsjepa_parameters
    }
    shared_parameters = [
        parameter for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in head_parameter_ids
    ]
    trainable_parameters = (shared_parameters + action_parameters + future_feature_parameters
                            + cross_view_parameters + lsjepa_parameters)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": shared_parameters,
                "lr": config.training.vision_learning_rate,
                "group_name": "vision",
            },
            {
                "params": action_parameters,
                "lr": config.training.get(
                    "action_learning_rate", config.training.vision_learning_rate
                ),
                "group_name": "action",
            },
            {
                "params": future_feature_parameters,
                "lr": config.training.get(
                    "future_feature_learning_rate", config.training.vision_learning_rate
                ),
                "group_name": "future_feature",
            },
        ] + ([{
                "params": cross_view_parameters,
                "lr": config.training.get(
                    "cross_view_learning_rate", config.training.vision_learning_rate
                ),
                "group_name": "cross_view",
            }] if cross_view_parameters else []) + ([{
                "params": lsjepa_parameters,
                "lr": config.training.get("lsjepa_learning_rate", 1.0e-4),
                "group_name": "lsjepa",
            }] if lsjepa_parameters else []),
        betas=tuple(config.training.betas),
        weight_decay=config.training.weight_decay,
        fused=device.type == "cuda",
    )
    warmup_steps = config.training.get("warmup_steps", 0)
    total_steps = config.training.epochs * len(loader)
    scheduler = create_lr_scheduler(optimizer, warmup_steps, total_steps, config.training.lr_min)

    start_epoch = 0
    global_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        validate_proprio_mode(config, checkpoint)
        if list(checkpoint["task_names"]) != list(dataset.task_names):
            raise ValueError("Checkpoint task names do not match the joint dataset")
        schedule_state = checkpoint["scheduler_state_dict"]
        saved_warmup = schedule_state.get("warmup_steps", 0)
        if saved_warmup != warmup_steps:
            raise ValueError(
                f"Checkpoint uses warmup_steps={saved_warmup}, config uses {warmup_steps}. "
                "Resume with the saved training configuration."
            )
        saved_unfreeze_epoch = checkpoint.get("backbone_unfreeze_epoch", 1)
        if saved_unfreeze_epoch != unfreeze_epoch:
            raise ValueError(
                f"Checkpoint uses unfreeze_epoch={saved_unfreeze_epoch}, config uses {unfreeze_epoch}. "
                "Resume with the saved training configuration."
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(schedule_state)
        start_epoch = checkpoint["epoch"]
        global_step = checkpoint["global_step"]

    run_name = args.run_name or datetime.now().strftime("lsjepa_%Y%m%d_%H%M%S")
    run_dir = Path(args.save_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, run_dir / "config_lsjepa.yaml")
    end_epoch = min(config.training.epochs, args.stop_epoch or config.training.epochs)
    print(
        f"device={device}, params={model.action_output.weight.dtype}, bf16_autocast={use_bf16}, "
        f"fused_adamw={optimizer.param_groups[0]['fused']}, use_proprio={model.use_proprio}, state_dim={model.state_dim}, "
        f"suites={list(config.dataset.task_suites)}, "
        f"episodes={len(dataset.episodes)}, frames={len(dataset)}, "
        f"tasks={len(dataset.task_names)}, latent_dim={model.latent_dim}, "
        f"action_mlp_input_dim={model.action_mlp_input_dim}, "
        f"future_feature_mlp_input_dim={model.future_feature_mlp_input_dim}, "
        f"future_rollout_steps={model.future_rollout_steps}, "
        f"future_action_chunk_size={model.future_action_chunk_size}, output={run_dir}"
    )
    print(f"warmup_steps={warmup_steps} total_steps={total_steps} global_step={global_step}")
    print(" ".join(f"lr_{group['group_name']}={group['lr']:.3e}" for group in optimizer.param_groups))

    cross_unfreeze_epoch = get_cross_view_unfreeze_epoch(config)
    for epoch in range(start_epoch, end_epoch):
        model.train()
        backbone_frozen = epoch + 1 < unfreeze_epoch
        set_backbone_frozen(model, backbone_frozen)
        cross_frozen = epoch + 1 < cross_unfreeze_epoch
        set_cross_view_frozen(model, cross_frozen)
        epoch_loss = torch.zeros((), device=device)
        batches = 0
        for batch_index, batch in enumerate(loader):
            if args.max_batches > 0 and batch_index >= args.max_batches:
                break
            distill_target = None
            if teacher_models:
                with torch.no_grad(), torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=use_bf16
                ):
                    t_pixels = batch["pixel_values"].to(device, non_blocking=True)
                    t_task_ids = batch["task_id"].to(device, non_blocking=True)
                    t_state = None
                    if model.use_proprio:
                        t_state = batch["state"].to(device, non_blocking=True)
                    t_preds = [
                        teacher(t_pixels, t_state, t_task_ids)["action"].float()
                        for teacher in teacher_models
                    ]
                    distill_target = torch.stack(t_preds, dim=0).mean(dim=0)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss, info = jepa_action_loss(
                    model, batch, config, distill_target=distill_target
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                trainable_parameters, config.training.grad_clip_norm
            )
            optimizer.step()
            global_step += 1
            batches += 1
            epoch_loss += loss.detach()
            if global_step % 20 == 0 or global_step in (1, warmup_steps, total_steps):
                extra_parts = []
                for key, label in (
                    ("next_action_loss", "next_action"),
                    ("future_feature_loss", "future_feature"),
                    ("distill_loss", "distill"),
                    ("ls_pred_loss", "ls_pred"),
                    ("lsad_action_loss", "lsad_act"),
                ):
                    if key in info:
                        extra_parts.append(f"{label}={float(info[key]):.6f}")
                extra = " ".join(extra_parts) + (" " if extra_parts else "")
                print(
                    f"epoch={epoch + 1} step={global_step} loss={float(loss.detach()):.6f} "
                    f"action={info['current_action_loss']:.6f} "
                    f"{extra}"
                    f"lr_vision={optimizer.param_groups[0]['lr']:.3e} "
                    f"lr_action={optimizer.param_groups[1]['lr']:.3e} "
                    f"lr_future={optimizer.param_groups[2]['lr']:.3e}"
                )
            scheduler.step()
        if batches == 0:
            raise RuntimeError("No training batches were produced")
        print(f"epoch={epoch + 1} mean_loss={float(epoch_loss / batches):.6f}")

        if (epoch + 1) % config.training.save_interval_epoch == 0 or (epoch + 1) == end_epoch:
            checkpoint_path = run_dir / f"checkpoint_epoch_{epoch + 1}.pt"
            save_checkpoint(
                checkpoint_path, model, optimizer, scheduler, epoch + 1,
                global_step, dataset.task_names,
                backbone_unfreeze_epoch=unfreeze_epoch
            )
            print(f"Saved {checkpoint_path}")


if __name__ == "__main__":
    main()
