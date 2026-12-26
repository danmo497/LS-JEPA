import json

import torch
from torch import nn

from models.vision_encoder import CrossView3DFusion, create_vision_encoder
from utils.image_preprocess_lsjepa import IMAGENET_MEAN, IMAGENET_STD


class LSJEPAPolicy(nn.Module):
    """LS-JEPA: latent-space world model for fast robot action prediction.

    A single end-to-end policy that jointly learns:
      * a wrist-view visual encoder (ResNet18 + adapter),
      * cross-view fusion with a third-person (agentview) camera,
      * an LS-JEPA branch (AR latent rollout + LSAD inverse-dynamics head,
        training-only auxiliary supervision), and
      * an action MLP head that outputs a 16-step action chunk.

    Inference is a single forward pass through the encoder + action head.
    """

    def __init__(self, config, task_names, norm_stats_path):
        super().__init__()
        self.config = config
        self.task_names = list(task_names)
        self.action_chunk_size = config.common.action_chunk_size
        self.action_dim = config.common.action_dim
        self.use_proprio = config.model.use_proprio
        if not isinstance(self.use_proprio, bool):
            raise ValueError("model.use_proprio must be a YAML boolean (true or false)")
        self.state_dim = config.common.state_dim if self.use_proprio else 0
        if self.use_proprio and self.state_dim not in (7, 14):
            raise ValueError("This policy expects a 7D EEF pose or 14D bimanual joint state")
        self.camera_names = tuple(config.dataset.camera_names)
        self.num_cameras = len(self.camera_names)
        self.embed_dim = config.model.embed_dim
        self.online_encoder = create_vision_encoder(config)
        if self.online_encoder.feature_dim != self.embed_dim:
            raise ValueError("model.embed_dim must match the CNN adapter output dimension")
        self.task_embedding = nn.Embedding(len(self.task_names), self.embed_dim)
        self.task_projection = nn.Linear(self.embed_dim, self.embed_dim)

        self.latent_dim = self.num_cameras * self.embed_dim

        self.action_mlp_input_dim = (
            self.latent_dim + self.embed_dim + self.state_dim
        )
        # Chunk-sized BPTT projection.
        self.future_action_projection = nn.Linear(
            self.action_chunk_size * self.action_dim, self.embed_dim
        )
        self.future_feature_mlp_input_dim = self.latent_dim + self.embed_dim
        self.mlp_input_dim = self.action_mlp_input_dim

        def build_mlp(hidden_dims, input_dim, config_name, *, dropout):
            hidden_dims = list(hidden_dims)
            if not hidden_dims or any(int(dim) <= 0 for dim in hidden_dims):
                raise ValueError(f"{config_name} must contain positive integers")
            layers = []
            for hidden_dim in hidden_dims:
                layers.extend([
                    nn.LayerNorm(input_dim),
                    nn.Linear(input_dim, int(hidden_dim)),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ])
                input_dim = int(hidden_dim)
            return nn.Sequential(*layers), input_dim

        self.action_mlp, action_hidden_dim = build_mlp(
            config.model.action_mlp.hidden_dims,
            self.action_mlp_input_dim,
            "model.action_mlp.hidden_dims",
            dropout=config.model.action_dropout,
        )
        self.action_output_norm = nn.LayerNorm(action_hidden_dim)
        self.action_output = nn.Linear(
            action_hidden_dim, self.action_chunk_size * self.action_dim
        )
        self.future_feature_mlp, future_hidden_dim = build_mlp(
            config.model.future_feature_mlp.hidden_dims,
            self.future_feature_mlp_input_dim,
            "model.future_feature_mlp.hidden_dims",
            dropout=config.model.future_feature_dropout,
        )
        self.future_feature_output_norm = nn.LayerNorm(future_hidden_dim)
        self.future_feature_output = nn.Linear(future_hidden_dim, self.latent_dim)

        # --- LS-JEPA branch: AR latent rollout + LSAD inverse head -----------
        lsj_config = config.model.get("lsjepa", None) or {}
        self.lsjepa_enabled = bool(lsj_config.get("enabled", False))
        if self.lsjepa_enabled:
            from models.lsjepa import LSJEPABranch
            self.lsjepa = LSJEPABranch(
                latent_dim=self.latent_dim,
                action_dim=self.action_dim,
                action_subchunk=int(lsj_config.get("action_subchunk", 4)),
                num_subchunks=int(lsj_config.get("num_subchunks", 4)),
                predictor_depth=int(lsj_config.get("predictor_depth", 4)),
                predictor_heads=int(lsj_config.get("predictor_heads", 8)),
                predictor_dim_head=int(lsj_config.get("predictor_dim_head", 64)),
                predictor_mlp_dim=int(lsj_config.get("predictor_mlp_dim", 1024)),
                predictor_dropout=float(lsj_config.get("predictor_dropout", 0.0)),
                lsad_layers=int(lsj_config.get("lsad_layers", 2)),
                lsad_heads=int(lsj_config.get("lsad_heads", 8)),
                lsad_model_dim=int(lsj_config.get("lsad_model_dim", 512)),
                lsad_ffn_dim=int(lsj_config.get("lsad_ffn_dim", 512)),
                lsad_dropout=float(lsj_config.get("lsad_dropout", 0.0)),
            )

        # --- Cross-view fusion with the third-person camera ------------------
        cross_cfg = config.model.get("cross_view", None) or {}
        self.cross_view_enabled = bool(cross_cfg.get("enabled", False))
        if self.cross_view_enabled:
            spatial_channels = self.online_encoder.backbone.layer4[-1].conv2.out_channels
            self.cross_view = CrossView3DFusion(
                embed_dim=self.embed_dim,
                spatial_dim=spatial_channels,
                code_dim=self.embed_dim,
                num_heads=int(cross_cfg.get("num_heads", 4)),
                dropout=float(cross_cfg.get("dropout", 0.0)),
                pretrained=bool(cross_cfg.get("pretrained", True)),
                depth_config=cross_cfg.get("depth", None),
                zero_init_out=bool(cross_cfg.get("zero_init_out", True)),
            )

        self.register_buffer(
            "image_mean", torch.tensor(IMAGENET_MEAN).view(1, 1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std", torch.tensor(IMAGENET_STD).view(1, 1, 3, 1, 1),
            persistent=False,
        )
        self.load_norm_stats(norm_stats_path)
        if hasattr(self, "register_load_state_dict_pre_hook"):
            self.register_load_state_dict_pre_hook(self._restore_legacy_norm_stats)
        else:
            self._register_load_state_dict_pre_hook(self._restore_legacy_norm_stats, with_module=True)
        bptt_config = config.model.get("future_feature_bptt", {})
        self.future_rollout_steps = int(bptt_config.get("steps", 4))
        self.future_action_chunk_size = int(bptt_config.get("action_chunk_size", 4))
        if self.future_rollout_steps <= 0 or self.future_action_chunk_size <= 0:
            raise ValueError("future_feature_bptt steps and action_chunk_size must be positive")
        expected_chunk_size = self.future_rollout_steps * self.future_action_chunk_size
        if self.action_chunk_size != expected_chunk_size:
            raise ValueError(
                f"common.action_chunk_size must equal BPTT steps × action_chunk_size "
                f"({self.future_rollout_steps} × {self.future_action_chunk_size} = "
                f"{expected_chunk_size}), got {self.action_chunk_size}"
            )
        self.future_action_projection = nn.Linear(
            self.future_action_chunk_size * self.action_dim, self.embed_dim
        )

    def load_norm_stats(self, path):
        with open(path, "r", encoding="utf-8") as file:
            stats = json.load(file)["libero"]
        dimensions = {"action": self.action_dim}
        if self.use_proprio:
            dimensions["proprio"] = self.state_dim
        self.norm_bounds = tuple(f"{name}_{bound}" for name in dimensions for bound in ("min", "max"))
        for name, dim in dimensions.items():
            for bound in ("min", "max"):
                values = torch.tensor(stats[name][bound], dtype=torch.float32)
                if name == "proprio" and values.shape == (8,):
                    values = values[:self.state_dim].clone()
                if values.shape != (dim,):
                    raise ValueError(f"Expected {dim} values in {name}_{bound}, got {values.shape}")
                self.register_buffer(f"{name}_{bound}", values)

    @staticmethod
    def _restore_legacy_norm_stats(module, state_dict, prefix, local_metadata,
                                   strict, missing_keys, unexpected_keys, error_msgs):
        for name in module.norm_bounds:
            key = prefix + name
            saved = state_dict.get(key)
            if saved is None or saved.dtype not in (torch.bfloat16, torch.float16):
                continue
            precise = getattr(module, name)
            if not torch.equal(precise.to(saved), saved):
                error_msgs.append(f"{key}: configured bounds do not match the legacy checkpoint")
                continue
            state_dict[key] = precise

    def _apply(self, fn, recurse=True):
        names = ("image_mean", "image_std", *self.norm_bounds)
        fp32_buffers = {name: getattr(self, name) for name in names}
        super()._apply(fn, recurse)
        for name, original in fp32_buffers.items():
            setattr(self, name, original.to(device=self.action_output.weight.device, dtype=torch.float32))
        return self

    def normalize_pixel_values(self, pixel_values):
        if pixel_values.dtype != torch.uint8:
            return pixel_values
        image = pixel_values.float().div_(255.0)
        image = (image - self.image_mean) / self.image_std
        return image.to(self.action_output.weight.dtype)

    def _normalize(self, values, minimum, maximum):
        denominator = (maximum - minimum).clamp_min(1e-6)
        return 2.0 * (values - minimum) / denominator - 1.0

    def normalize_action(self, action):
        return self._normalize(action.float(), self.action_min, self.action_max)

    def normalize_state(self, state):
        return self._normalize(state.float(), self.proprio_min, self.proprio_max)

    def denormalize_action(self, action):
        denominator = (self.action_max - self.action_min).clamp_min(1e-6)
        return (action.float() + 1.0) * 0.5 * denominator + self.action_min

    def encode(self, pixel_values, depth=None):
        pixel_values = self.normalize_pixel_values(pixel_values)
        batch, cameras = pixel_values.shape[:2]
        features = self.online_encoder(pixel_values.flatten(0, 1))
        return features.reshape(batch, cameras * self.embed_dim)

    def encode_with_spatial(self, pixel_values, depth=None):
        pixel_values = self.normalize_pixel_values(pixel_values)
        batch, cameras = pixel_values.shape[:2]
        global_feat, spatial = self.online_encoder._extract_spatial(
            pixel_values.flatten(0, 1)
        )
        return global_feat.reshape(batch, cameras * self.embed_dim), spatial

    def _prepare_mlp_input(self, features, state, task_ids):
        task_features = self.task_projection(self.task_embedding(task_ids))
        inputs = [features.flatten(1)]
        inputs.append(task_features)
        if self.use_proprio:
            if state is None or state.flatten(1).shape[1] != self.state_dim:
                raise ValueError(f"Expected {self.state_dim} proprio values per sample")
            inputs.append(self.normalize_state(state.flatten(1)).to(dtype=features.dtype))
        return torch.cat(inputs, dim=1)

    def predict_action(self, features, state, task_ids):
        mlp_input = self._prepare_mlp_input(features, state, task_ids)
        hidden = self.action_output_norm(self.action_mlp(mlp_input))
        return self.action_output(hidden).reshape(
            features.shape[0], self.action_chunk_size, self.action_dim
        )

    def fuse_agentview(self, features, spatial, agent_pixel_values, agent_depth=None):
        """Cross-view fusion: enrich wrist latent/spatial map with agentview RGB."""
        if not self.cross_view_enabled or agent_pixel_values is None or spatial is None:
            return features, spatial, None
        agent_in = agent_pixel_values
        if agent_in.ndim == 4:
            agent_in = agent_in.unsqueeze(1)
        agent_norm = self.normalize_pixel_values(agent_in)
        if agent_norm.ndim == 5:
            agent_norm = agent_norm.squeeze(1)
        return self.cross_view(
            features, spatial, agent_norm, agent_depth=agent_depth
        )

    def encode_fused(self, pixel_values, depth=None, agent_pixel_values=None,
                     agent_depth=None):
        """Encode wrist and fuse agentview; returns (features, spatial, av_code)."""
        if self.cross_view_enabled:
            features, spatial = self.encode_with_spatial(pixel_values, depth)
            if agent_pixel_values is not None:
                features, spatial, av_code = self.fuse_agentview(
                    features, spatial, agent_pixel_values, agent_depth=agent_depth
                )
            else:
                av_code = None
        else:
            features, spatial, av_code = self.encode(pixel_values, depth), None, None
        return features, spatial, av_code

    def future_feature_step(self, features, action_sequence):
        expected_shape = (
            features.shape[0], self.future_action_chunk_size, self.action_dim
        )
        if tuple(action_sequence.shape) != expected_shape:
            raise ValueError(
                f"Expected action sequence shape {expected_shape}, got {tuple(action_sequence.shape)}"
            )
        action_features = self.future_action_projection(
            action_sequence.flatten(1).to(dtype=features.dtype)
        )
        mlp_input = torch.cat([features, action_features], dim=1)
        hidden = self.future_feature_output_norm(self.future_feature_mlp(mlp_input))
        return self.future_feature_output(hidden)

    def predict_future_feature(self, features, action_sequence):
        expected_shape = (features.shape[0], self.action_chunk_size, self.action_dim)
        if tuple(action_sequence.shape) != expected_shape:
            raise ValueError(
                f"Expected action sequence shape {expected_shape}, got {tuple(action_sequence.shape)}"
            )
        action_chunks = action_sequence.reshape(
            features.shape[0], self.future_rollout_steps,
            self.future_action_chunk_size, self.action_dim,
        )
        predicted_features = features
        for step_actions in action_chunks.unbind(dim=1):
            predicted_features = self.future_feature_step(predicted_features, step_actions)
        return predicted_features

    def predict_latent_rollout(self, features_t, prev_features, actions):
        if not self.lsjepa_enabled:
            raise RuntimeError("LS-JEPA branch is disabled in this config")
        return self.lsjepa.predict_rollout(features_t, prev_features, actions)

    def predict_lsad_actions(self, features_t, features_future):
        if not self.lsjepa_enabled:
            raise RuntimeError("LS-JEPA branch is disabled in this config")
        return self.lsjepa.inverse_actions(features_t, features_future)

    def predict(self, features, state, task_ids, action_sequence=None,
                spatial=None, depth=None, av_code=None, prev_features=None):
        future_features = None
        if action_sequence is not None:
            future_features = self.predict_future_feature(features, action_sequence)
        return {
            "action": self.predict_action(features, state, task_ids),
            "future_features": future_features,
        }

    def forward(self, pixel_values, state, task_ids, action_sequence=None, depth=None,
                agent_pixel_values=None, agent_depth=None,
                prev_pixel_values=None, prev_depth=None, prev_agent_pixel_values=None,
                prev_agent_depth=None, prev_features=None):
        if self.cross_view_enabled:
            features, spatial = self.encode_with_spatial(pixel_values, depth)
            if agent_pixel_values is not None:
                features, spatial, _ = self.fuse_agentview(
                    features, spatial, agent_pixel_values, agent_depth=agent_depth
                )
        else:
            features, spatial = self.encode(pixel_values, depth), None
        return self.predict(features, state, task_ids, action_sequence,
                            spatial=spatial, depth=depth, prev_features=prev_features)


def create_jepa_model(config, task_names, norm_stats_path):
    return LSJEPAPolicy(config, task_names, norm_stats_path)
