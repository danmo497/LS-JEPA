<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/logo-dark-v3.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/logo-light-v3.png">
    <img src="assets/brand/logo-light-v3.png" width="640" alt="LS-JEPA logo">
  </picture>

  <h1>LS-JEPA: Learning Long Short-Term Dynamics for Fast Latent Planning</h1>

  <p><strong>Long-horizon planning at latent speed — a 0.03B latent world model at 8.6 ms per action chunk.</strong></p>

  <p>
    <a href="https://arxiv.org/abs/2612.40732"><img src="https://img.shields.io/badge/arXiv-2612.40732-b31b1b.svg?style=flat-square" alt="arXiv"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg?style=flat-square" alt="License"></a>
    <a href="https://github.com/danmo497/LS-JEPA/releases/tag/weights-v1"><img src="https://img.shields.io/badge/Weights-Releases-2ea44f.svg?style=flat-square" alt="Weights"></a>
    <a href="#libero-10-long-success-rate-comparison"><img src="https://img.shields.io/badge/Leaderboard-LIBERO--Long-f59e0b.svg?style=flat-square" alt="Leaderboard"></a>
  </p>
</div>

<p align="center">
  <img src="assets/brand/hero-banner-v3.png" width="100%" alt="LS-JEPA: long-horizon planning at latent speed — 0.03B parameters, 8.6 ms per action chunk, 97.0% on LIBERO-Long, 98.05% LIBERO average">
</p>

**📄 Paper:** [LS-JEPA: Learning Long Short-Term Dynamics for Fast Latent Planning](https://arxiv.org/abs/2612.40732) · [PDF](https://arxiv.org/pdf/2612.40732)

Official implementation of **LS-JEPA**, an end-to-end latent world model that jointly learns forward and inverse dynamics across **Long- and Short-Term** temporal scales for **fast latent planning**.

---

## ✨ Overview

LS-JEPA combines one-step prediction with fixed-horizon autoregressive rollout, while an endpoint-conditioned **Long Short-Term Action Decoder (LSAD)** reconstructs both individual actions and multi-step action sequences from latent displacements. At inference time, a **Test-Time Replanning (TTR)** strategy decodes a goal-directed action sequence and applies a one-step correction from a fresh observation — enabling accurate control with **zero candidate-sequence sampling**.

---

## 🚀 Highlights

- **98.92%** macro-average success on Push-T, OGBench-Cube, Reacher, and Two-Room, with only **11 ms** planning time per decision.
- **98.05%** average success rate across the four LIBERO manipulation suites, with **0.03B** inference parameters and **8.6 ms** per action chunk.
- **76.13%** average success rate under the seven distribution shifts of LIBERO-Plus (zero-shot).
- Trained without embodied pretraining (10 epochs on LeWorldModel tasks, 45 epochs on LIBERO).

---

## 🛠️ Quick Start

**Requirements.** Python ≥ 3.10 and the packages in [`requirements.txt`](requirements.txt) (`torch`, `torchvision`, `numpy`, `omegaconf`, `h5py`, `einops`, `tqdm`, `imageio`, `opencv-python`). Evaluation additionally requires [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and `robosuite`. A detailed Chinese guide covering the architecture, losses and usage is available in [`docs/README_zh.md`](docs/README_zh.md).

**1. Download the checkpoint.** `ckpt_lsjepa_e45.pt` (624,503,200 bytes / ≈ 595.6 MiB) is hosted as a GitHub Release asset instead of a tracked git file, because GitHub rejects blobs larger than 100 MB:

```bash
mkdir -p weights
curl -L -o weights/ckpt_lsjepa_e45.pt \
  https://github.com/danmo497/LS-JEPA/releases/download/weights-v1/ckpt_lsjepa_e45.pt
```

SHA-256: `5f6000f7eecbdb83330762bcef6209a3054690f4fae766c3955570ccf502739f`

**2. Evaluate on LIBERO.** Point `LIBERO_HOME` to your LIBERO checkout:

```bash
export LIBERO_HOME=/path/to/LIBERO
python eval_lsjepa.py \
  --config configs/lsjepa.yaml \
  --checkpoint weights/ckpt_lsjepa_e45.pt \
  --task_suite libero_10
```

`--task_suite` accepts `libero_spatial`, `libero_object`, `libero_goal` and `libero_10`. `eval_routed_lsjepa.py` supports task-conditioned routed / ensembled evaluation, and `eval_plus_lsjepa.py` runs the LIBERO-Plus distribution-shift evaluation.

**3. Train from scratch.** Convert LIBERO to 224×224 HDF5, set `dataset.dataset_dirs` in [`configs/lsjepa.yaml`](configs/lsjepa.yaml) to your local paths, then run:

```bash
python train_lsjepa.py --config configs/lsjepa.yaml --save_dir ./checkpoints --run_name lsjepa
```

**Repository layout**

```
├── train_lsjepa.py, eval_lsjepa.py, eval_plus_lsjepa.py, eval_routed_lsjepa.py
├── models/        # LSJEPAPolicy, vision encoders, LS-JEPA branch, LSAD decoder
├── configs/       # lsjepa.yaml (98.05% main configuration) + normalization statistics
├── dataloader/    # LIBERO HDF5 dataset and collate utilities
├── utils/         # preprocessing, training helpers, LIBERO env wrapper, video utils
├── docs/          # README_zh.md (detailed Chinese documentation)
└── weights/       # git-ignored; put the downloaded checkpoint here
```

---

## 📊 Benchmark Results

### Four Low-Dimensional Control Tasks

LS-JEPA achieves state-of-the-art results on all four visual control benchmarks with the **TTR** deployment strategy (zero candidate-sequence sampling):

| Task | LeWorldModel (CEM) | LS-JEPA (TTR) |
|:----:|:------------------:|:-------------:|
| Push-T | 96.0 | **96.0** |
| OGBench-Cube | 74.0 | **100.0** |
| Reacher | 86.0 | **99.67** |
| Two-Room | 87.0 | **100.0** |
| **Macro-average** | 85.75 | **98.92** |

*LeWorldModel numbers follow the CEM $300\times(30/10)$ deployment reported in the original paper. LS-JEPA uses TTR with zero candidate-sequence sampling.*

<div align="center">
  <table>
    <tr>
      <td align="center"><img src="assets/tasks/pusht.png" width="200"><br><b>Push-T</b></td>
      <td align="center"><img src="assets/tasks/cube.png" width="200"><br><b>OGBench-Cube</b></td>
      <td align="center"><img src="assets/tasks/reacher.png" width="200"><br><b>Reacher</b></td>
      <td align="center"><img src="assets/tasks/tworoom.png" width="200"><br><b>Two-Room</b></td>
    </tr>
  </table>
</div>

**Rollout demonstrations**:

| Push-T | OGBench-Cube | Reacher | Two-Room |
|:------:|:------------:|:-------:|:--------:|
| <img src="assets/videos/gif2_pusht.gif" width="220"> | <img src="assets/videos/gif2_cube.gif" width="220"> | <img src="assets/videos/gif2_reacher.gif" width="220"> | <img src="assets/videos/gif2_tworoom.gif" width="220"> |

### LIBERO Manipulation Suites

LS-JEPA attains a **98.05%** average success rate across the four LIBERO suites — outperforming much larger vision-language-action (VLA) models — with only **0.03B** inference parameters:

| Method | Params | Latency (ms) | Spatial | Object | Goal | Long | **Avg.** |
|:-------|:------:|:------------:|:-------:|:------:|:----:|:----:|:--------:|
| LingBot-VA | ~5B | — | 98.5 | 99.6 | 97.2 | 98.5 | 98.5 |
| Joint-WAM | 6B | — | 99.6 | 99.4 | 98.2 | 96.8 | 98.5 |
| Faster-WAM | ~5B | 66.5 | 99.6 | 99.8 | 98.2 | 98.2 | 99.0 |
| X-VLA | 0.9B | — | 98.2 | 98.6 | 97.8 | 97.6 | 98.1 |
| Motus | — | — | 96.8 | 99.8 | 96.6 | 97.6 | 97.7 |
| Fast-WAM | 6B | 190 | 98.2 | 100.0 | 97.0 | 95.2 | 97.6 |
| VLA-JEPA | — | — | 96.2 | 99.6 | 97.2 | 95.8 | 97.2 |
| OpenVLA-OFT | 7B | 112 | 97.6 | 98.4 | 97.9 | 94.5 | 97.1 |
| π₀.₅ | 3.3B | 485 | 98.8 | 98.2 | 98.0 | 92.4 | 96.9 |
| UniVLA | ~7B | — | 96.5 | 96.8 | 95.6 | 92.0 | 95.2 |
| π₀ | 3.3B | — | 96.8 | 98.8 | 95.8 | 85.2 | 94.2 |
| SmolVLA | 0.45B | 245 | 90.0 | 96.0 | 92.0 | 71.0 | 87.3 |
| WorldVLA | 7B | — | 87.6 | 96.2 | 83.4 | 60.0 | 81.8 |
| OpenVLA | 7B | 240 | 84.7 | 88.4 | 79.2 | 53.7 | 76.5 |
| Octo-Base | 93M | — | 78.9 | 85.7 | 84.6 | 51.1 | 75.1 |
| **LS-JEPA (Ours)** | **0.03B** | **8.6** | **99.6** | **98.2** | **97.4** | **97.0** | **98.05** |

**LIBERO rollout demonstrations:**

| LIBERO-Spatial | LIBERO-Object | LIBERO-10 (Long) |
|:--------------:|:-------------:|:----------------:|
| <img src="assets/videos/gif2_libero_spatial.gif" width="220"> | <img src="assets/videos/gif2_libero_object.gif" width="220"> | <img src="assets/videos/gif2_libero_10.gif" width="220"> |

**LIBERO-10 successful rollouts** (three representative tasks):

| Task 0 — Put both the alphabet soup & tomato sauce in the basket | Task 1 — Put both the cream cheese box & butter in the basket | Task 2 — Turn on the stove and put the moka pot on it |
|:------:|:------:|:------:|
| <img src="assets/videos/gif_libero10_task0.gif" width="220"> | <img src="assets/videos/gif_libero10_task1.gif" width="220"> | <img src="assets/videos/gif_libero10_task2.gif" width="220"> |

### LIBERO-Plus (Distribution Shift)

Under the seven distribution shifts of LIBERO-Plus (zero-shot, trained on LIBERO), LS-JEPA achieves a **76.13%** average success rate:

| Method | Camera | Robot | Lang. | Light | Backg. | Noise | Layout | **Avg.** |
|:-------|:------:|:-----:|:-----:|:-----:|:------:|:-----:|:------:|:--------:|
| π₀.₅ | 75.4 | 77.5 | 85.6 | 96.9 | 94.6 | 89.7 | 85.7 | 85.7 |
| VLA-JEPA | 63.3 | 67.1 | 85.4 | 95.6 | 93.6 | 66.3 | 85.1 | 79.5 |
| Faster-WAM | 53.8 | 71.6 | 94.7 | 96.3 | 61.3 | 63.6 | 79.1 | 73.6 |
| OpenVLA-OFT | 56.4 | 31.9 | 79.5 | 88.7 | 93.3 | 75.8 | 74.2 | 69.6 |
| Joint-WAM | 37.5 | 64.5 | 93.0 | 95.0 | 55.9 | 47.3 | 79.6 | 66.3 |
| π₀-Fast | 65.1 | 21.6 | 61.0 | 73.2 | 73.2 | 74.4 | 68.8 | 61.6 |
| π₀ | 13.8 | 6.0 | 58.8 | 85.0 | 81.4 | 79.0 | 68.9 | 53.6 |
| Fast-WAM | 18.8 | 45.7 | 70.1 | 83.2 | 45.7 | 29.8 | 62.7 | 49.1 |
| UniVLA | 1.8 | 46.2 | 69.6 | 69.0 | 81.0 | 21.2 | 31.9 | 42.9 |
| NORA | 2.2 | 37.0 | 65.1 | 45.7 | 58.6 | 12.8 | 62.1 | 39.0 |
| WorldVLA | 0.1 | 27.9 | 41.6 | 43.7 | 17.1 | 10.9 | 38.0 | 25.0 |
| OpenVLA | 0.8 | 3.5 | 23.0 | 8.1 | 34.8 | 15.2 | 28.5 | 15.6 |
| **LS-JEPA (Ours)** | **79.4** | **69.7** | **97.3** | **88.1** | **54.0** | **68.6** | **72.5** | **76.13** |

**LIBERO-Plus rollout demonstrations** (successful rollouts under distribution shift):

| Category | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | LIBERO-10 (Long) |
|:--------:|:--------------:|:-------------:|:-----------:|:----------------:|
| **Camera Viewpoint** | <img src="assets/videos/gif_plus_spatial_cam.gif" width="160"> | <img src="assets/videos/gif_plus_object_cam.gif" width="160"> | <img src="assets/videos/gif_plus_goal_cam.gif" width="160"> | <img src="assets/videos/gif_plus_l10_cam.gif" width="160"> |
| **Language Instruction** | <img src="assets/videos/gif_plus_spatial_lang.gif" width="160"> | <img src="assets/videos/gif_plus_object_lang.gif" width="160"> | <img src="assets/videos/gif_plus_goal_lang.gif" width="160"> | <img src="assets/videos/gif_plus_l10_lang.gif" width="160"> |
| **Light Condition** | <img src="assets/videos/gif_plus_spatial_light.gif" width="160"> | <img src="assets/videos/gif_plus_object_light.gif" width="160"> | <img src="assets/videos/gif_plus_goal_light.gif" width="160"> | <img src="assets/videos/gif_plus_l10_light.gif" width="160"> |

### LIBERO-10 (Long) Success-Rate Comparison

The table below collects reported **LIBERO-10 (Long)** success rates of 25 VLA / world-action-model (WAM) baselines, sorted in descending order together with parameter count and inference latency. LS-JEPA reaches **97.0%** with only **0.03B** inference parameters and **8.6 ms** per action chunk.

| Rank | Method | Type | Params | LIBERO-10 Success | Latency (ms/chunk) |
|:---:|:-------|:----:|:------:|:-----------------:|:------------------:|
| 1 | 🏆 LingBot-VA | WAM | 5.5B | 98.5% | 4,482 |
| 2 | 🥈 X-VLA | VLA | 0.9B | 97.6% | 199–211** |
| 2 | 🥈 Motus | WAM | 8–8.7B | 97.6% | 3,231 |
| 2 | 🥈 Cosmos Policy | WAM | 2–2.1B | 97.6% | 1,413 |
| **3** | 🥉 **LS-JEPA (Ours)** | **JEPA** | **0.03B** | **97.0%** | **8.6** |
| 3 | 🥉 ACoT-VLA | VLA | 3.8B | 97.0% | 112** |
| 3 | 🥉 LaWAM | WAM | 2.3B | 97.0% | 187 |
| 3 | 🥉 CoLa-WAM-B | WAM | 0.5B | 97.0% | 16.5 |
| 4 | π₀.₅ + JEPA Objective | WAM / Hybrid | 3B | 96.4% | 78 |
| 5 | SpikingWAM | WAM | 0.077B | 95.8% | 4.4*** |
| 6 | TurboVLA | VLA | 0.2B | 95.2% | n/r |
| 6 | Fast-WAM | WAM | 6–6.7B | 95.2% | 486 |
| 7 | JEPA-WAM | WAM | 0.5B | 94.6% | 76 |
| 8 | OpenVLA-OFT | VLA | 7–7.7B | 94.5% | 99 |
| 9 | GR00T-N1.6 | VLA | 3.3B | 94.4% | 259 |
| 10 | LiLa-WAM | WAM | 0.5B | 94.2% | 85 |
| 11 | ResVLA | VLA | 2B | 92.8% | 62 |
| 12 | π₀.₅ | VLA | 3.4–3.5B | 92.4% | 220 |
| 13 | Evo-1 | VLA | 0.77B | 92.3% | n/r |
| 14 | F1 | WAM | 4B | 91.3% | 399 |
| 15 | π₀ | VLA | 3.2–3.5B | 85.2% / 88.4%* | 220 |
| 16 | π₀-FAST | VLA | 3.3B | 60.2% | 353 |
| 17 | OpenVLA | VLA | 7.5B | 53.7% | 240 |
| — | OpenWAM-α | WAM | 6B | — | 170 |
| — | Being-H0.7 | WAM | 3B | — | n/r |

**Notes**

- **Ranking.** Ranks are dense: methods with the same success rate share a rank and subsequent ranks are not skipped (23 methods with reported numbers → 17 ranks). LS-JEPA is tied for **3rd** at 97.0% together with ACoT-VLA, LaWAM and CoLa-WAM-B; the top rank is held by LingBot-VA (98.5%), followed by three methods at 97.6%. The top three tiers are marked with 🏆 (rank 1), 🥈 (rank 2) and 🥉 (rank 3) beside the method name.
- **Latency.** Values are milliseconds per action chunk as reported by the respective sources. Hardware, batch size and chunk length differ across methods, so latency should be read as indicative rather than a strictly controlled comparison; LS-JEPA's 8.6 ms is measured on a single RTX 4090. Numbers in this column may differ from the `Latency (ms)` column of the LIBERO Manipulation Suites table above, which was collected separately.
- **Missing entries.** OpenWAM-α and Being-H0.7 have no verifiable LIBERO-10 (Long) number in the same comparison table; they are listed for completeness and excluded from the ranking. `n/r` = not reported.
- **Qualifiers** (`*`, `**`, `***`) are annotations carried over from the source comparison table (e.g., latency ranges); refer to the corresponding papers for exact measurement conditions.

### RobotWin

### Real Robot

---

## ⚙️ Key Facts

| Property | Value |
|:---------|:------|
| Training (LeWorldModel tasks) | 10 epochs |
| Training (LIBERO suites) | 45 epochs |
| Inference parameters | 0.03B |
| Planning time (four tasks) | **11 ms** per decision (TTR, zero sampling) |
| Action-chunk latency (LIBERO) | **8.6 ms** per chunk on RTX 4090 |
| Diffusion-free | Single forward pass generates the full action sequence |

---

## 📖 Citation

If you find this work useful, please cite:

```bibtex
@article{liu2026lsjepa,
  title={LS-JEPA: Learning Long Short-Term Dynamics for Fast Latent Planning},
  author={Liu, Sihai and Wang, Jiangliu},
  journal={arXiv preprint arXiv:2612.40732},
  year={2026},
  eprint={2612.40732},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2612.40732}
}
```

---

## 📄 License

Released under the [MIT License](LICENSE) © 2026 LS-JEPA Authors. The pre-trained checkpoint [`ckpt_lsjepa_e45.pt`](https://github.com/danmo497/LS-JEPA/releases/tag/weights-v1) is distributed under the same license.
