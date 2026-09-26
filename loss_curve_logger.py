"""Epoch-level CSV and PNG logging for the four fast-JEPA objectives."""

from __future__ import annotations

import csv
from pathlib import Path

import lightning as pl
import torch


# stable_pretraining logs under ``fit/``; some Lightning setups use ``train/``.
_METRIC_PREFIXES = ("fit", "train")


def _prefixed_keys(suffix: str) -> tuple[str, ...]:
    return tuple(f"{prefix}/{suffix}" for prefix in _METRIC_PREFIXES)


LOSS_KEYS = {
    "short_prediction": _prefixed_keys("loss_prediction"),
    "long_prediction": _prefixed_keys("loss_prediction_long"),
    "short_action": _prefixed_keys("loss_action_short"),
    "long_action": _prefixed_keys("loss_action_long"),
}

WEIGHT_KEYS = {
    "short_prediction_weight": _prefixed_keys("weight_short_prediction"),
    "long_prediction_weight": _prefixed_keys("weight_long_prediction"),
    "short_action_weight": _prefixed_keys("weight_short_action"),
    "long_action_weight": _prefixed_keys("weight_long_action"),
}

AUX_KEYS = {
    "total_loss": _prefixed_keys("loss_total"),
    "latent_feature_std": _prefixed_keys("latent_feature_std"),
    "encoder_grad_norm": _prefixed_keys("encoder_grad_norm"),
    "predictor_grad_norm": _prefixed_keys("predictor_grad_norm"),
    "decoder_grad_norm": _prefixed_keys("lsad_grad_norm"),
}

WEIGHTED_KEYS = {
    "weighted_short_prediction": ("short_prediction", "short_prediction_weight"),
    "weighted_long_prediction": ("long_prediction", "long_prediction_weight"),
    "weighted_short_action": ("short_action", "short_action_weight"),
    "weighted_long_action": ("long_action", "long_action_weight"),
}


class FourLossCurveCallback(pl.Callback):
    """Write epoch means to ``four_losses.csv`` and ``four_losses.png``."""

    def __init__(self, output_dir):
        super().__init__()
        self.output_dir = Path(output_dir)
        self.rows = []

    @staticmethod
    def _metric(metrics, base_keys):
        # Lightning adds ``_epoch`` when on_step and on_epoch are both enabled.
        if isinstance(base_keys, str):
            base_keys = (base_keys,)
        for base_key in base_keys:
            for key in (f"{base_key}_epoch", base_key):
                value = metrics.get(key)
                if value is not None:
                    if torch.is_tensor(value):
                        return float(value.detach().float().cpu())
                    return float(value)
        return float("nan")

    def on_train_epoch_end(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        metrics = trainer.callback_metrics
        row = {"epoch": int(trainer.current_epoch) + 1}
        for name, keys in LOSS_KEYS.items():
            row[name] = self._metric(metrics, keys)
        for name, keys in WEIGHT_KEYS.items():
            row[name] = self._metric(metrics, keys)
        for name, keys in AUX_KEYS.items():
            row[name] = self._metric(metrics, keys)
        for name, (loss_name, weight_name) in WEIGHTED_KEYS.items():
            loss_value, weight_value = row.get(loss_name), row.get(weight_name)
            row[name] = loss_value * weight_value
        if trainer.optimizers:
            row["learning_rate"] = float(trainer.optimizers[0].param_groups[0]["lr"])
        else:
            row["learning_rate"] = float("nan")
        self.rows.append(row)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._write_csv()
        self._write_plot()

    def on_fit_end(self, trainer, pl_module):
        self._write_final_diagnosis(trainer, status="completed")

    def on_exception(self, trainer, pl_module, exception):
        # Preserve a useful partial report for interrupted/failed runs.
        self._write_final_diagnosis(
            trainer, status=f"failed: {type(exception).__name__}: {exception}"
        )

    def _write_final_diagnosis(self, trainer, status):
        if not trainer.is_global_zero or not self.rows:
            return
        from diagnose_training import diagnose, make_plot, write_report

        metrics = trainer.callback_metrics
        success = None
        for key, value in metrics.items():
            if "success" in str(key).lower():
                try:
                    success = float(value.detach().float().cpu())
                except (AttributeError, TypeError, ValueError):
                    try:
                        success = float(value)
                    except (TypeError, ValueError):
                        pass
        stats, findings = diagnose(self.rows, success)
        diagnosis_dir = self.output_dir / "diagnosis"
        diagnosis_dir.mkdir(parents=True, exist_ok=True)
        write_report(
            diagnosis_dir / "diagnosis.md", self.rows, stats, findings,
            success, run_status=status,
        )
        make_plot(diagnosis_dir / "diagnosis.png", self.rows)
        import json
        payload = {
            "run_status": status,
            "success": success,
            "stats": stats,
            "findings": findings,
        }
        (diagnosis_dir / "diagnosis.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[Fast MultiScale JEPA] automatic diagnosis: {diagnosis_dir}")

    def _write_csv(self):
        path = self.output_dir / "four_losses.csv"
        fields = [
            "epoch", *LOSS_KEYS.keys(), *WEIGHT_KEYS.keys(),
            *WEIGHTED_KEYS.keys(), *AUX_KEYS.keys(), "learning_rate"
        ]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.rows)

    def _write_plot(self):
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            # CSV remains the source of truth when matplotlib is unavailable.
            return

        epochs = [row["epoch"] for row in self.rows]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for name in ("short_prediction", "long_prediction"):
            axes[0].plot(epochs, [r[name] for r in self.rows], marker="o", label=name)
        for name in ("short_action", "long_action"):
            axes[1].plot(epochs, [r[name] for r in self.rows], marker="o", label=name)
        axes[0].set_title("State prediction losses")
        axes[1].set_title("Action reconstruction losses")
        for axis in axes:
            axis.set_xlabel("Epoch")
            axis.set_ylabel("Raw loss")
            axis.grid(alpha=0.3)
            axis.legend()
        fig.tight_layout()
        fig.savefig(self.output_dir / "four_losses.png", dpi=180)
        plt.close(fig)
