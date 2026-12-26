import torch
from torch import nn
from torchvision.models import resnet18


class ConcatSelfAttentionAdapter(nn.Module):
    def __init__(self, feat_dim, embed_dim, query_num, depth, num_heads, dropout):
        super().__init__()
        self.query_num = query_num
        self.input_norm = nn.LayerNorm(feat_dim)
        self.feature_proj = nn.Linear(feat_dim, embed_dim)
        self.query_tokens = nn.Parameter(torch.empty(1, query_num, embed_dim))
        nn.init.trunc_normal_(self.query_tokens, std=0.02)
        layer = nn.TransformerEncoderLayer(
            embed_dim,
            num_heads,
            embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.self_attention = nn.TransformerEncoder(
            layer, depth, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, features, extra_tokens=None):
        features = self.feature_proj(self.input_norm(features))
        queries = self.query_tokens.expand(features.shape[0], -1, -1)
        parts = [queries, features]
        if extra_tokens is not None:
            parts.append(extra_tokens.to(dtype=features.dtype))
        joined = self.self_attention(torch.cat(parts, dim=1))
        return self.norm(joined[:, : self.query_num])


class ResNet18AdapterEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        encoder_config = config.model.vision_encoder
        adapter_config = config.model.adapter
        self.embed_dim = config.model.embed_dim
        self.feature_dim = self.embed_dim
        query_num = adapter_config.get("query_num", 1)
        depth = adapter_config.get("depth", 2)
        num_heads = adapter_config.get("num_heads", 8)
        if not isinstance(query_num, int) or query_num <= 0:
            raise ValueError("model.adapter.query_num must be a positive integer")
        if self.embed_dim % num_heads:
            raise ValueError("model.embed_dim must be divisible by model.adapter.num_heads")
        weights = "DEFAULT" if encoder_config.get("pretrained", False) else None
        self.backbone = resnet18(weights=weights)
        self.backbone.avgpool = nn.Identity()
        self.backbone.fc = nn.Identity()
        self.adapter = ConcatSelfAttentionAdapter(
            feat_dim=self.backbone.layer4[-1].conv2.out_channels,
            embed_dim=self.embed_dim,
            query_num=query_num,
            depth=depth,
            num_heads=num_heads,
            dropout=config.model.vision_dropout,
        )

    def _extract_spatial(self, pixel_values, depth=None):
        """Return (global_query_feat, spatial_layer4_feat)."""
        backbone = self.backbone
        backbone_input = pixel_values
        features = backbone.conv1(backbone_input)
        features = backbone.bn1(features)
        features = backbone.relu(features)
        features = backbone.maxpool(features)
        features = backbone.layer1(features)
        features = backbone.layer2(features)
        features = backbone.layer3(features)
        spatial = backbone.layer4(features)
        tokens = spatial.flatten(2).transpose(1, 2)
        global_feat = self.adapter(tokens).squeeze(1)
        return global_feat, spatial

    def forward(self, pixel_values, depth=None):
        return self._extract_spatial(pixel_values, depth)[0]


def create_vision_encoder(config):
    if config.model.vision_encoder.get("type") != "resnet18":
        raise ValueError("This version only supports vision_encoder.type=resnet18")
    return ResNet18AdapterEncoder(config)


class AgentViewEncoder(nn.Module):
    """Third-person (agentview) RGB encoder for cross-view fusion."""

    def __init__(self, embed_dim=384, pretrained=True):
        super().__init__()
        weights = "DEFAULT" if pretrained else None
        self.backbone = resnet18(weights=weights)
        self.backbone.avgpool = nn.Identity()
        self.backbone.fc = nn.Identity()
        self.spatial_dim = self.backbone.layer4[-1].conv2.out_channels
        self.embed_dim = int(embed_dim)
        self.global_norm = nn.LayerNorm(2 * self.spatial_dim)
        self.global_proj = nn.Linear(2 * self.spatial_dim, self.embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, 49, self.spatial_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, images):
        b = self.backbone
        x = b.conv1(images)
        x = b.bn1(x)
        x = b.relu(x)
        x = b.maxpool(x)
        x = b.layer1(x)
        x = b.layer2(x)
        x = b.layer3(x)
        x = b.layer4(x)
        tokens = x.flatten(2).transpose(1, 2)
        if tokens.shape[1] == self.pos_embed.shape[1]:
            tokens = tokens + self.pos_embed
        pooled = torch.cat([tokens.mean(dim=1), tokens.amax(dim=1)], dim=-1)
        return tokens, self.global_proj(self.global_norm(pooled))


class CrossView3DFusion(nn.Module):
    """Agentview <-> wrist cross-view fusion.

    * Spatial fusion: the wrist 7x7 spatial map attends to agentview tokens via
      cross-attention; a zero-init residual keeps the model identical to the
      wrist-only parent at step 0.
    * Global fusion: pooled agentview context is added to the wrist latent.
    """

    def __init__(self, embed_dim, spatial_dim, code_dim, num_heads=4, dropout=0.0,
                 pretrained=True, depth_config=None, zero_init_out=True):
        super().__init__()
        self.agent_encoder = AgentViewEncoder(embed_dim=embed_dim, pretrained=pretrained)
        self.q_norm = nn.LayerNorm(spatial_dim)
        self.kv_norm = nn.LayerNorm(spatial_dim)
        self.attn = nn.MultiheadAttention(
            spatial_dim, num_heads, dropout=float(dropout), batch_first=True
        )
        scale = 0.0 if zero_init_out else 0.02
        for mod in (self.attn.out_proj,):
            nn.init.normal_(mod.weight, 0.0, scale) if scale > 0 else nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)
        self.global_out = nn.Linear(embed_dim, embed_dim)
        nn.init.normal_(self.global_out.weight, 0.0, scale) if scale > 0 else nn.init.zeros_(self.global_out.weight)
        nn.init.zeros_(self.global_out.bias)
        self.global_out2 = nn.Linear(spatial_dim, embed_dim)
        nn.init.normal_(self.global_out2.weight, 0.0, scale) if scale > 0 else nn.init.zeros_(self.global_out2.weight)
        nn.init.zeros_(self.global_out2.bias)
        self.prior_norm = nn.LayerNorm(spatial_dim)
        self.prior_out = nn.Linear(spatial_dim, code_dim, bias=False)
        nn.init.normal_(self.prior_out.weight, 0.0, scale) if scale > 0 else nn.init.zeros_(self.prior_out.weight)

    def forward(self, wrist_features, wrist_spatial, agent_images, agent_depth=None):
        batch, channels, height, width = wrist_spatial.shape
        a_tokens, a_global = self.agent_encoder(agent_images)
        w_tokens = wrist_spatial.flatten(2).transpose(1, 2)
        kv = self.kv_norm(a_tokens)
        attended, _ = self.attn(self.q_norm(w_tokens), kv, kv, need_weights=False)
        fused_tokens = w_tokens + attended.to(dtype=w_tokens.dtype)
        fused_spatial = fused_tokens.transpose(1, 2).reshape(batch, channels, height, width)
        attended_pool = attended.mean(dim=1).to(dtype=wrist_features.dtype)
        fused_features = (
            wrist_features
            + self.global_out(a_global).to(dtype=wrist_features.dtype)
            + self.global_out2(attended_pool)
        )
        summary = fused_tokens.mean(dim=1) + a_tokens.mean(dim=1)
        prior_code = self.prior_out(self.prior_norm(summary))
        return fused_features, fused_spatial, prior_code
