from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from omegaconf import open_dict
from stable_pretraining import data as dt
from lightning.pytorch.callbacks import Callback


def _sanitize_path_token(token: str) -> str:
    """Make a config token safe as a single path component."""
    return (
        str(token)
        .strip()
        .replace("\\", "_")
        .replace("/", "_")
        .replace(" ", "_")
        .replace(".", "p")
    )


def build_distinct_run_name(cfg) -> str:
    """Build a non-colliding checkpoint path relative to $STABLEWM_HOME.

    Layout:
        {dataset}/{method}/{method}_T{H}_s{seed}_lr{lr}_{YYYYMMDD_HHMMSS}

    ``T{H}`` is included when ``lsad.horizon`` is set so T-ablation runs
    (e.g. T=3/5/7/10) never share the same checkpoint directory.
    """
    method = _sanitize_path_token(cfg.method.name)
    data_path = Path(str(cfg.data.dataset.name))
    # Keep parent folders in the token (e.g. ogbench/cube_....h5).
    dataset = _sanitize_path_token(str(data_path.with_suffix("")))
    seed = cfg.seed
    lr = _sanitize_path_token(cfg.optimizer.lr)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    horizon = None
    if cfg.get("lsad") is not None and cfg.lsad.get("horizon", None) is not None:
        horizon = int(cfg.lsad.horizon)
    if horizon is not None:
        leaf = f"{method}_T{horizon}_s{seed}_lr{lr}_{stamp}"
    else:
        leaf = f"{method}_s{seed}_lr{lr}_{stamp}"
    return f"{dataset}/{method}/{leaf}"


def resolve_checkpoint_run_name(cfg) -> str:
    """Resolve distinctive checkpoint name and write it back onto cfg.

    Priority:
      1. ``ckpt.name`` if set (resume / explicit override)
      2. auto path: ``{dataset}/{method}/{method}_s{seed}_lr{lr}_{timestamp}``

    Bare defaults like ``lewm`` / ``hydra.job.id`` are never used for saving,
    so successive AutoDL runs cannot overwrite each other.
    """
    custom = None
    if cfg.get("ckpt") is not None:
        custom = cfg.ckpt.get("name", None)
    if custom:
        run_name = str(custom).strip().strip("/\\")
    else:
        run_name = build_distinct_run_name(cfg)

    with open_dict(cfg):
        cfg.output_model_name = run_name
        cfg.subdir = run_name
        if cfg.get("ckpt") is None:
            cfg.ckpt = {}
        cfg.ckpt.name = run_name
    return run_name


def grad_norm(module: torch.nn.Module) -> torch.Tensor:
    """L2 norm of gradients for parameters that currently have a grad."""
    norms = [
        p.grad.detach().float().norm(2)
        for p in module.parameters()
        if p.grad is not None
    ]
    if not norms:
        return torch.tensor(0.0)
    return torch.stack(norms).norm(2)


def get_img_preprocessor(source: str, target: str, img_size: int = 224):
    imagenet_stats = dt.dataset_stats.ImageNet
    to_image = dt.transforms.ToImage(**imagenet_stats, source=source, target=target)
    resize = dt.transforms.Resize(img_size, source=source, target=target)
    return dt.transforms.Compose(to_image, resize)


class ZScoreNormalizer:
    """Picklable z-score normalizer — uses a class instead of a closure so it
    survives pickle when DataLoader workers are spawned (required by LanceDataset)."""

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, x):
        return ((x - self.mean) / self.std).float()


def get_column_normalizer(dataset, source: str, target: str):
    """Get normalizer for a specific column in the dataset."""
    col_data = dataset.get_col_data(source)
    data = torch.from_numpy(np.array(col_data))
    data = data[~torch.isnan(data).any(dim=1)]
    mean = data.mean(0, keepdim=True).clone()
    std = data.std(0, keepdim=True).clone()
    return dt.transforms.WrapTorchTransform(ZScoreNormalizer(mean, std), source=source, target=target)

class SaveCkptCallback(Callback):
    """Callback to save model checkpoint after each epoch using save_pretrained."""

    def __init__(self, run_name, cfg, epoch_interval: int = 1):
        super().__init__()
        self.run_name = run_name
        self.cfg = cfg
        self.epoch_interval = epoch_interval

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)

        if trainer.is_global_zero:
            if (trainer.current_epoch + 1) % self.epoch_interval == 0:
                self._save(pl_module.model, trainer.current_epoch + 1)

            if (trainer.current_epoch + 1) == trainer.max_epochs:
                self._save(pl_module.model, trainer.current_epoch + 1)

    def _save(self, model, epoch):
        from stable_worldmodel.wm.utils import save_pretrained
        save_pretrained(
            model,
            run_name=self.run_name,
            config=self.cfg,
            filename=f'weights_epoch_{epoch}.pt',
        )