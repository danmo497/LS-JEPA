# LS-JEPA: Latent-Space Joint Embedding Predictive Architecture for Robot Manipulation

> 端到端潜空间世界模型，联合学习长、短时间尺度下的前向动力学与逆动力学，用于快速潜空间规划与机器人操作。

本仓库是 LS-JEPA 方法在 **LIBERO 四个评测套件上取得 98.05% 平均成功率**的主结果架构的开源版本，代码已精简为只包含核心架构，移除了历史消融实验中未使用的分支。

> 英文主页（论文链接、完整实验结果与 GIF 演示）见仓库根目录的 [README.md](../README.md)，论文地址：[arXiv:2612.40732](https://arxiv.org/abs/2612.40732)。

---

## 一、结果概览

| 评测套件 | 成功率 | 说明 |
|---|---|---|
| LIBERO-Spatial | **99.6%** | 空间关系 |
| LIBERO-Object | **98.2%** | 物体交互 |
| LIBERO-Goal | **97.4%** | 目标导向 |
| LIBERO-10 (Long) | **97.0%** | 长程任务 |
| **平均** | **98.05%** | 论文主表数字 |

- 总参数量：**52.13M**（其中推理时参与计算的约 33M）
- 推理参数量：约 **30M**
- 训练方式：无具身预训练，LIBERO 上训练 **45 epoch**

---

## 二、方法架构

LS-JEPA 是一个端到端潜空间世界模型，核心思想是通过**潜空间的前向动力学（预测未来表征）与逆动力学（从表征差逆解动作）**的双向约束，学习一个同时具备时间一致性与可规划性的表征。

### 2.1 视觉编码（双相机 + 跨视图融合）

| 模块 | 说明 |
|---|---|
| **腕部相机编码** | `ResNet18AdapterEncoder`：ImageNet 预训练 ResNet-18 + `ConcatSelfAttentionAdapter`（3 层 × 8 头 × 1 query，embed_dim=384），输入 `robot0_eye_in_hand` 腕部相机 224×224 |
| **第三视角编码** | `AgentViewEncoder`：独立 ResNet-18 流，输出 7×7 空间 token grid + 池化全局描述子，带可学习 2D 位置编码，输入 `agentview` 相机 |
| **跨视图融合** | `CrossView3DFusion`（**核心模块**）：腕部 7×7 空间图对 agentview tokens 做 cross-attention（zero-init 残差）+ 全局描述子注入 |

### 2.2 潜空间动力学（LS-JEPA 分支）

| 组件 | 说明 |
|---|---|
| **AR Predictor** | `ARPredictor`：双帧历史 + AdaLN-zero，4 层 8 头，做 action-conditioned 自回归潜空间 rollout：`z_t → z_{t+16}`，**无 teacher forcing**（4 个子块循环回传预测潜变量） |
| **LSAD 逆动力学头** | `MultiScaleActionDecoder`：2 层 8 头 512 维，从 `Δz = z_{t+16} - z_t` 逆解 16 步动作（4 子块 × 4 步） |

### 2.3 动作解码

- 主动作头：`action_mlp`（3 × 1024）+ `action_output`，输入融合特征 + proprio（7 维）+ task embedding，输出 16 步动作 chunk（7 维：末端位置/姿态 + 夹爪）。
- 推理时用**主动作头**；LSAD 逆动力学头与 AR predictor 仅训练时提供辅助监督。

---

## 三、损失函数体系

主结果配置实际回传梯度的损失共 **3 项**：

```
total_loss = current_action_loss           # λ = 1.0
           + 0.25 × ls_pred_loss           # LS-JEPA AR 潜空间预测
           + 0.25 × lsad_action_loss       # LSAD 逆动力学
```

| 损失项 | 权重 λ | 定义 |
|---|---|---|
| `current_action_loss` | 1.0 | 主动作头 L1 回归（`action_loss: l1`），按 `action_mask` 加权 |
| `ls_pred_loss` | 0.25 | AR rollout 预测 `z_{t+16}` 与真实未来特征 MSE，按 `future_observation_mask` 加权 |
| `lsad_action_loss` | 0.25 | LSAD 从 `Δz` 逆解动作的 L1 回归，按 `action_mask` 加权 |

以下损失项在主线配置中**权重为 0，不生效**：

- `next_action_loss`（`lambda_next_action=0.0`）
- `future_feature_loss`（`lambda_future_feature=0.0`）

跨视图融合（CrossView3DFusion）是**特征增强**，不产生独立损失，但会通过影响 `features_t` 间接作用于上述损失。

---

## 四、目录结构

```
LS-JEPA/
├── README.md                       # 英文主页（论文与完整结果）
├── docs/
│   └── README_zh.md                # 本说明文件（中文详细文档）
├── requirements.txt                # Python 依赖
├── train_lsjepa.py                 # 训练入口
├── eval_lsjepa.py                  # 标准评测入口
├── eval_plus_lsjepa.py             # LIBERO-Plus 分布偏移评测入口
├── eval_routed_lsjepa.py           # 多套件路由评测入口
├── models/
│   ├── policy.py                   # LSJEPAPolicy 主模型（含 create_jepa_model）
│   ├── vision_encoder.py           # ResNet18AdapterEncoder / AgentViewEncoder / CrossView3DFusion
│   ├── losses.py                   # jepa_action_loss 主损失函数
│   ├── lsjepa.py                   # LSJEPABranch（AR rollout + LSAD）
│   ├── lsjepa_module.py            # ARPredictor / ConditionalBlock
│   └── lsad.py                     # MultiScaleActionDecoder
├── configs/
│   ├── lsjepa.yaml                 # 98.05% 主结果训练配置
│   └── libero_all_stats_proprio7.json   # 归一化统计量
├── dataloader/
│   └── libero_dataset.py           # LIBERO 数据加载器
├── utils/
│   ├── image_preprocess_lsjepa.py
│   ├── training.py
│   ├── libero_env_lsjepa.py
│   └── video_utils_lsjepa.py
└── weights/
    └── ckpt_lsjepa_e45.pt          # 预训练权重（约 595.6 MiB，需从 Releases 下载，未纳入 git）
```

---

## 五、依赖环境

Python ≥ 3.10，核心依赖见 [`requirements.txt`](../requirements.txt)：

```
torch
torchvision
numpy
omegaconf
h5py
einops
tqdm
imageio
opencv-python
```

评测（以及 LIBERO 环境仿真）还需安装 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 及其依赖（`robosuite` 等），并设置环境变量：

```bash
export LIBERO_HOME=/path/to/LIBERO      # 指向你的 LIBERO 仓库
```

`utils/libero_env_lsjepa.py` 与 `eval_plus_lsjepa.py` 默认读取 `LIBERO_HOME`；未设置时默认 `~/LIBERO`。

---

## 六、模型权重

权重文件 **`ckpt_lsjepa_e45.pt`**（LIBERO 98.05% 主结果，seed=8，unfreeze epoch=30，共 45 epoch）大小约 **624,503,200 字节（约 595.6 MiB）**，超过 GitHub 单文件 100 MB 限制，因此**不放在 git 仓库中**，而是作为 GitHub Release 附件提供：

- 发布页：<https://github.com/danmo497/LS-JEPA/releases/tag/weights-v1>
- 直接下载：<https://github.com/danmo497/LS-JEPA/releases/download/weights-v1/ckpt_lsjepa_e45.pt>
- SHA-256：`5f6000f7eecbdb83330762bcef6209a3054690f4fae766c3955570ccf502739f`

下载并校验：

```bash
mkdir -p weights
curl -L -o weights/ckpt_lsjepa_e45.pt \
  https://github.com/danmo497/LS-JEPA/releases/download/weights-v1/ckpt_lsjepa_e45.pt
sha256sum weights/ckpt_lsjepa_e45.pt
# 期望：5f6000f7eecbdb83330762bcef6209a3054690f4fae766c3955570ccf502739f
```

> 仓库的 `.gitignore` 已忽略 `weights/*.pt`；把权重放在 `weights/ckpt_lsjepa_e45.pt` 即可直接使用下方的评测命令。

---

## 七、使用方法

### 训练

1. 将 LIBERO 数据转换为 HDF5 格式（224×224），并修改 `configs/lsjepa.yaml` 中的 `dataset.dataset_dirs` 为实际路径（归一化统计量已使用仓库自带的 `configs/libero_all_stats_proprio7.json`）。
2. 启动训练：

```bash
python train_lsjepa.py \
  --config configs/lsjepa.yaml \
  --save_dir <输出目录> \
  --run_name <实验名>
```

### 评测（加载权重）

```bash
export LIBERO_HOME=/path/to/LIBERO
python eval_lsjepa.py \
  --config configs/lsjepa.yaml \
  --checkpoint weights/ckpt_lsjepa_e45.pt \
  --task_suite libero_10
```

`--task_suite` 可选 `libero_spatial`、`libero_object`、`libero_goal`、`libero_10`；`--num_trials`（默认 50）、`--max_tasks`、`--no_video` 可按需调整。

LIBERO-Plus 分布偏移评测使用 `eval_plus_lsjepa.py`（`--plan` / `--worker` / `--merge` 三阶段，需要设置 `LIBERO_HOME` 指向 LIBERO-Plus 仓库），多套件路由评测使用 `eval_routed_lsjepa.py`。

---

## 八、关键开关说明

| 开关 | 位置 | 说明 |
|---|---|---|
| `cross_view.enabled=true` | `model.cross_view` | 跨视图融合，本方法区别于退化版（无融合）的关键开关 |
| `lsjepa.enabled=true` | `model.lsjepa` | LS-JEPA 分支（AR rollout + LSAD） |
| `lambda_pred=0.25` | `model.lsjepa` | AR 潜空间预测损失权重 |
| `lambda_lsad=0.25` | `model.lsjepa` | LSAD 逆动力学损失权重 |

复现 98.05% 时务必保持上述开关开启。

---

## 九、许可证

本仓库代码与发布的预训练权重 [`ckpt_lsjepa_e45.pt`](https://github.com/danmo497/LS-JEPA/releases/tag/weights-v1) 均采用 [MIT License](../LICENSE)（© 2026 LS-JEPA Authors）。
