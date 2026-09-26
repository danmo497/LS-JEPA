# LS-JEPA

Implementation of LS-JEPA with a Long Short-term Action Decoder (LSAD).
This repository contains model definitions, training, loss logging, and CEM
evaluation code for anonymous review.

## Repository structure

```text
config/
  train/
    data/             # Training datasets
    launcher/         # Training launcher and logging settings
    model/            # Model architecture
    new_fast_multiscale_jepa.yaml
    new_fast_multiscale_jepa_no_lp.yaml
    new_fast_multiscale_jepa_short_only.yaml
  eval/
    launcher/         # Evaluation launcher settings
    solver/           # CEM solver settings
    pusht.yaml
    reacher.yaml
    cube.yaml
    tworoom.yaml
train.py              # Training entry point
train_forward.py      # Training objectives
jepa.py               # World model
lsad.py               # Action decoder
ldad.py               # Compatibility with older checkpoint configurations
module.py             # Neural network modules
utils.py              # Data transforms and checkpoint utilities
loss_curve_logger.py  # Loss logging
diagnose_training.py  # Training diagnostics
eval.py               # CEM evaluation
```

Keep this directory structure intact. Files such as `pusht.yaml`, `tworoom.yaml`,
and `local.yaml` have different roles in the training and evaluation directories.
They are not duplicates and must not be flattened into the repository root.

## Environment

Use Python 3.10 or newer. Default training uses a CUDA GPU and bfloat16 precision.
Simulator evaluation is intended for Linux with EGL rendering.
Install a matching PyTorch/torchvision pair for your CUDA environment, then:

```bash
pip install "stable-worldmodel[train,env]" stable-pretraining hydra-core omegaconf lightning numpy einops scikit-learn matplotlib
```

This is a starting dependency list, not a locked or independently verified
reproduction environment. Simulator dependencies may need additional setup.

## Datasets

Datasets and pretrained checkpoints are not included. Prepare the corresponding
HDF5 datasets and set the storage directories:

```bash
export STABLEWM_HOME=/path/to/storage
export LOCAL_DATASET_DIR="$STABLEWM_HOME"
```

| Task | Training option | Dataset configured for training | Evaluation config |
| --- | --- | --- | --- |
| PushT | `data=pusht` | `pusht_expert_train.h5` | `pusht` |
| Reacher | `data=dmc` | `reacher.h5` | `reacher` |
| Cube | `data=ogb` | `ogbench/cube_single_expert.h5` | `cube` |
| TwoRoom | `data=tworoom` | `tworoom.h5` | `tworoom` |

See `config/train/data/` for the required columns. Dataset acquisition and
preprocessing details are not included in this snapshot. Override
`data.dataset.name=/absolute/path/to/dataset.h5` for training or
`eval.dataset_name=/absolute/path/to/dataset.h5` for evaluation when needed.
Evaluation defaults to offline data loading; prepare the data first.

## Training

Run commands from the repository root:

```bash
python train.py --config-name=new_fast_multiscale_jepa data=pusht wandb.enabled=false
```

Use another training data option from the table for a different task.
Training prints the checkpoint locations. Epoch weights are named
`weights_epoch_<epoch>.pt`.

### Ablations

```bash
python train.py --config-name=new_fast_multiscale_jepa_no_lp data=pusht
python train.py --config-name=new_fast_multiscale_jepa_short_only data=pusht
```

The first configuration disables the long-horizon prediction loss; the second
disables both long-horizon prediction and long-horizon action loss weights.
Inspect each YAML for its full settings, including batch size.

## Evaluation

```bash
python eval.py -cn pusht policy=/absolute/path/to/weights_epoch_10.pt seed=0 eval.num_eval=100 eval.goal_offset_steps=25 eval.eval_budget=50
```

Select `reacher`, `cube`, or `tworoom` with `-cn` for the other tasks. Use a
checkpoint trained for the corresponding task. Without a `policy` override,
the evaluation configuration selects the random-policy baseline.

## Validation scope

Source syntax and configuration composition have been checked locally.
Full training and simulator evaluation have not been independently reproduced
for this release. This snapshot does not establish reproduction of every
experiment in the manuscript. External W&B logging is disabled by default.
