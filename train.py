import os
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict

from module import SIGReg
from train_forward import (
    lejepa_forward,
    is_fast_multiscale,
    loss_curriculum_mode,
    sigreg_loss_weight,
    use_sigreg_in_training,
    validate_method_lsad_config,
    require_explicit_lsad_horizon,
    print_ls_jepa_startup_audit,
)
from utils import (
    get_column_normalizer,
    get_img_preprocessor,
    SaveCkptCallback,
    grad_norm,
    resolve_checkpoint_run_name,
)
from loss_curve_logger import FourLossCurveCallback


class GradNormCallback(pl.Callback):
    """Log encoder / predictor / LSAD grad norms after backward."""

    def on_after_backward(self, trainer, pl_module):
        model = pl_module.model
        logs = {
            "train/encoder_grad_norm": grad_norm(model.encoder),
            "train/predictor_grad_norm": grad_norm(model.predictor),
        }
        if getattr(model, "lsad", None) is not None:
            logs["train/lsad_grad_norm"] = grad_norm(model.lsad)
        pl_module.log_dict(logs, on_step=True, sync_dist=True)


@hydra.main(version_base=None, config_path="./config/train", config_name="new_fast_multiscale_jepa")
def run(cfg):
    #########################
    ##       dataset       ##
    #########################

    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset_name = dataset_cfg.pop("name")
    cache_dir = os.environ.get("LOCAL_DATASET_DIR", None)
    dataset = swm.data.load_dataset(
        dataset_name, transform=None, cache_dir=cache_dir, **dataset_cfg
    )
    transforms = [
        get_img_preprocessor(source="pixels", target="pixels", img_size=cfg.img_size)
    ]

    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith("pixels"):
                continue
            normalizer = get_column_normalizer(dataset, col, col)
            transforms.append(normalizer)

        cfg.model.action_encoder.input_dim = (
            cfg.data.dataset.frameskip * dataset.get_dim("action")
        )
        if cfg.get("lsad", {}).get("enabled", False) and "lsad" in cfg.model:
            cfg.model.lsad.action_dim = cfg.model.action_encoder.input_dim
            cfg.model.lsad.latent_dim = cfg.embed_dim
            # Keep max_action_horizon >= explicit horizon; do not silently raise H.
            if cfg.lsad.get("horizon", None) is not None:
                h = int(cfg.lsad.horizon)
                max_h = int(cfg.model.lsad.get("max_action_horizon", 5))
                if h > max_h:
                    raise ValueError(
                        f"lsad.horizon={h} exceeds model.lsad.max_action_horizon={max_h}"
                    )

    transform = spt.data.transforms.Compose(*transforms)
    dataset.transform = transform

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = spt.data.random_split(
        dataset, lengths=[cfg.train_split, 1 - cfg.train_split], generator=rnd_gen
    )

    train = torch.utils.data.DataLoader(
        train_set, **cfg.loader, shuffle=True, drop_last=True, generator=rnd_gen
    )
    val = torch.utils.data.DataLoader(
        val_set, **cfg.loader, shuffle=False, drop_last=False
    )

    ##############################
    ##       model / optim      ##
    ##############################

    method = validate_method_lsad_config(cfg, model=None)

    world_model = hydra.utils.instantiate(cfg.model)
    validate_method_lsad_config(cfg, model=world_model)

    if method in {"delta_jepa"} or is_fast_multiscale(method):
        require_explicit_lsad_horizon(cfg.lsad)
        h = int(cfg.lsad.horizon)
        max_h = int(cfg.model.lsad.max_action_horizon)
        if h > max_h:
            raise ValueError(
                f"lsad.horizon={h} exceeds model.lsad.max_action_horizon={max_h}"
            )

    optimizers = {
        "model_opt": {
            "modules": "model",
            "optimizer": dict(cfg.optimizer),
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
            "interval": "epoch",
        },
    }

    data_module = spt.data.DataModule(train=train, val=val)

    # LeWM / M-JEPA+SIGReg: construct SIGReg; plain Delta-JEPA / fast multiscale: off.
    sigreg_module = (
        SIGReg(**cfg.loss.sigreg.kwargs)
        if use_sigreg_in_training(method, cfg)
        else None
    )

    world_model = spt.Module(
        model=world_model,
        sigreg=sigreg_module,
        forward=partial(lejepa_forward, cfg=cfg),
        optim=optimizers,
    )

    if method in {"delta_jepa"} or is_fast_multiscale(method):
        assert world_model.model.lsad is not None
        if sigreg_loss_weight(cfg) > 0.0:
            assert world_model.sigreg is not None, "SIGReg requested but not registered"
        else:
            assert world_model.sigreg is None, "Delta-JEPA must not register SIGReg"
        n_lsad = sum(p.numel() for p in world_model.model.lsad.parameters())
        print(f"[{method}] action-decoder parameters: {n_lsad}")
        model_ids = {id(p) for p in world_model.model.parameters()}
        lsad_ids = {id(p) for p in world_model.model.lsad.parameters()}
        assert lsad_ids.issubset(model_ids), "LSAD params missing from model.parameters()"
        if method == "delta_jepa":
            print_ls_jepa_startup_audit(
                cfg,
                world_model.model,
                frameskip=int(cfg.data.dataset.frameskip),
                grouped_action_dim=int(cfg.model.action_encoder.input_dim),
            )
        else:
            cur = loss_curriculum_mode(cfg.loss)
            if cur == "flat":
                print(
                    f"[{method}] flat curriculum: L_sp + L_sa + L_lp + L_la "
                    "at full config weights from epoch 1 (no ramp)"
                )
            else:
                print(f"[{method}] 10-epoch progressive curriculum")
                print("epoch 1:   short_pred=1, short_action=10")
                print("epoch 2:   + long_pred=0.5, long_action=1 (encoder detached)")
                print("epoch 3:   long_pred=1, long_action=1 (full gradient)")
                print("epoch 4-10: long_pred=1, long_action=2")
            if sigreg_loss_weight(cfg) > 0.0:
                print(
                    f"SIGReg: lambda={sigreg_loss_weight(cfg):g} "
                    "(LeWM-style, added to four-loss total)"
                )

    ##########################
    ##       training       ##
    ##########################

    # Distinctive, non-overwriting checkpoint root:
    #   $STABLEWM_HOME/{dataset}/{method}/{method}_s{seed}_lr{lr}_{timestamp}/
    #   $STABLEWM_HOME/checkpoints/{same}/
    run_name = resolve_checkpoint_run_name(cfg)
    run_dir = Path(swm.data.utils.get_cache_dir(sub_folder="checkpoints"), run_name)
    weight_dir = Path(swm.data.utils.get_cache_dir(), run_name)
    print(f"[ckpt] epoch weights (save_pretrained): {weight_dir}")
    print(f"[ckpt] run dir (config / lightning / curves): {run_dir}")
    print(f"[ckpt] eval policy name: {run_name}")

    logger = None
    if cfg.wandb.enabled:
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        OmegaConf.save(cfg, f)

    object_dump_callback = SaveCkptCallback(
        run_name=run_name,
        cfg=cfg.model,
        epoch_interval=1,
    )

    callbacks = [object_dump_callback]
    if method in {"delta_jepa"} or is_fast_multiscale(method):
        callbacks.append(GradNormCallback())
    if is_fast_multiscale(method):
        curve_dir = run_dir / cfg.loss_curve.output_subdir
        callbacks.append(FourLossCurveCallback(curve_dir))
        print(f"[{method}] loss curves: {curve_dir}")

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=callbacks,
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )

    # Leaf-only filename inside the already-distinct run_dir.
    ckpt_path = run_dir / "model_weights.ckpt"
    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        ckpt_path=ckpt_path if ckpt_path.exists() else None,
    )

    manager()
    return


if __name__ == "__main__":
    run()
