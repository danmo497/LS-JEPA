# LS-JEPA: Learning Long Short-Term Dynamics for Fast Latent Planning

<p align="center">
  <a href="https://arxiv.org/abs/XXXX.XXXXX"><img src="https://img.shields.io/badge/arXiv-Paper-b31b1b.svg?style=flat-square" alt="arXiv"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/License-TBD-lightgrey.svg?style=flat-square" alt="License"></a>
  <a href="https://github.com/danmo497/LS-JEPA"><img src="https://img.shields.io/badge/GitHub-LS--JEPA-blue.svg?style=flat-square" alt="GitHub"></a>
</p>

**Code is coming soon.**

Official implementation of **LS-JEPA**, an end-to-end latent world model that jointly learns forward and inverse dynamics across **Long- and Short-Term** temporal scales for **fast latent planning**.

> **Authors**: Sihai Liu, Jiangliu Wang
> **Affiliation**: Shenzhen Technology University, Shenzhen, China

---

## ✨ Overview

LS-JEPA combines one-step prediction with fixed-horizon autoregressive rollout, while an endpoint-conditioned **Long Short-Term Action Decoder (LSAD)** reconstructs both individual actions and multi-step action sequences from latent displacements. At inference time, a **Test-Time Replanning (TTR)** strategy decodes a goal-directed action sequence and applies a one-step correction from a fresh observation — enabling accurate control with **zero candidate-sequence sampling**.

---

## 🚀 Highlights

- **98.92%** macro-average success on Push-T, OGBench-Cube, Reacher, and Two-Room, with only **11 ms** planning time per decision.
- **98.05%** average success rate across the four LIBERO manipulation suites, with **0.03B** inference parameters and **8.6 ms** per action chunk.
- **76.13%** average success rate under the seven distribution shifts of LIBERO-Plus (zero-shot).
- Trained for **10 epochs** from scratch — no embodied pretraining required.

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

**Rollout demonstrations** (green frames mark successful endpoints):

| Push-T | OGBench-Cube | Reacher | Two-Room |
|:------:|:------------:|:-------:|:--------:|
| <img src="assets/videos/gif2_pusht.gif" width="220"> | <img src="assets/videos/gif2_cube.gif" width="220"> | <img src="assets/videos/gif2_reacher.gif" width="220"> | <img src="assets/videos/gif2_tworoom.gif" width="220"> |

### LIBERO Manipulation Suites

LS-JEPA attains a **98.05%** average success rate across the four LIBERO suites — outperforming much larger vision-language-action (VLA) models — with only **0.03B** inference parameters:

| Method | Params | Latency (ms) | Spatial | Object | Goal | Long | **Avg.** |
|:-------|:------:|:------------:|:-------:|:------:|:----:|:----:|:--------:|
| $\pi$0.5 | 3.3B | 485 | 98.8 | 98.2 | 98.0 | 92.4 | 96.9 |
| OpenVLA-OFT | 7B | 112 | 97.6 | 98.4 | 97.9 | 94.5 | 97.1 |
| VLA-JEPA | — | — | 96.2 | 99.6 | 97.2 | 95.8 | 97.2 |
| Faster-WAM | ~5B | 66.5 | 99.6 | 99.8 | 98.2 | 98.2 | 99.0 |
| **LS-JEPA (Ours)** | **0.03B** | **8.6** | **99.6** | 98.2 | 97.4 | 97.0 | **98.05** |

**LIBERO rollout demonstrations:**

| LIBERO-Spatial | LIBERO-Object | LIBERO-10 (Long) |
|:--------------:|:-------------:|:----------------:|
| <img src="assets/videos/gif2_libero_spatial.gif" width="220"> | <img src="assets/videos/gif2_libero_object.gif" width="220"> | <img src="assets/videos/gif2_libero_10.gif" width="220"> |

### LIBERO-Plus (Distribution Shift)

Under the seven distribution shifts of LIBERO-Plus (zero-shot, trained on LIBERO), LS-JEPA achieves a **76.13%** average success rate:

| Method | Camera | Robot | Lang. | Light | Backg. | Noise | Layout | **Avg.** |
|:-------|:------:|:-----:|:-----:|:-----:|:------:|:-----:|:------:|:--------:|
| $\pi$0.5 | 75.4 | 77.5 | 85.6 | 96.9 | 94.6 | 89.7 | 85.7 | 85.7 |
| VLA-JEPA | 63.3 | 67.1 | 85.4 | 95.6 | 93.6 | 66.3 | 85.1 | 79.5 |
| Faster-WAM | 53.8 | 71.6 | 94.7 | 96.3 | 61.3 | 63.6 | 79.1 | 73.6 |
| OpenVLA-OFT | 56.4 | 31.9 | 79.5 | 88.7 | 93.3 | 75.8 | 74.2 | 69.6 |
| **LS-JEPA (Ours)** | **79.4** | 69.7 | **97.3** | 88.1 | 54.0 | 68.6 | 72.5 | **76.13** |

---

## ⚙️ Key Facts

| Property | Value |
|:---------|:------|
| Training | 10 epochs, from scratch (no embodied pretraining) |
| Inference parameters | 0.03B |
| Planning time (four tasks) | **11 ms** per decision (TTR, zero sampling) |
| Action-chunk latency (LIBERO) | **8.6 ms** per chunk on RTX 4090 |
| Diffusion-free | Single forward pass generates the full action sequence |

---

## 📖 Citation

If you find this work useful, please cite:

```bibtex
@article{lsjepa,
  title={LS-JEPA: Learning Long Short-Term Dynamics for Fast Latent Planning},
  author={Liu, Sihai and Wang, Jiangliu},
  year={2026}
}
```

---

## 🗓️ Status

- [x] Paper (arXiv submission)
- [ ] Release training and evaluation code
- [ ] Release pretrained checkpoints
- [ ] Add environment setup instructions

**Code and pretrained checkpoints will be released soon. Stay tuned.**
