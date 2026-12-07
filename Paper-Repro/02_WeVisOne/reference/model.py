"""
02_WeVisOne 极简复现 —— 核心网络架构（VLM 骨干 + 9.6M 风格轻量像素解码器）(model.py)

对应论文：WeVisOne-VL: Unified Visual Perception from Objects to Pixels (arXiv:2610.31329)
对应章节：Section 3.2 (Model Architecture: §3.2.1 Visual Feature Adapter,
          §3.2.2 Box-guided Query Decoder, §3.2.3 Instance-Conditioned Dense Prediction)
参考官方源码：
  - wevisone_vl/mask_decoder.py (WeVisOneMaskDecoder 全套核心模块)
  - wevisone_vl/msda.py (纯 PyTorch 多尺度可变形注意力)
  - training/sft/model.py (FinalHiddenCapture 与冻结/微调策略)

所有像素解码器模块（FourierPE1D、BoxFourierEncoder、MaskQueryBuilder、
SameScaleMSDAEncoder、MultiScaleDeformableAttention、DINOMaskDecoder、
AdditivePixelFusion、DynamicMaskPredictor、FullCanvasAlphaCascadeHead）均严格
按照官方开源代码脱水提炼，并附带逐行 Tensor Shape 注释与官方工程细节说明。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 0. 模型配置（默认使用极简 Toy 尺寸，注释中标注官方 9.6M 释放版配置）
# =============================================================================
@dataclass
class WeVisOneConfig:
    # --- 词表与图像网格 ---
    vocab_size: int = 1016          # UnifiedPerceptionTokenizer 词表大小
    img_token_id: int = 3           # <IMG> 占位 token_id
    obj_token_id: int = 6           # <OBJ> 桥接 token_id
    image_size: int = 64            # 官方: 1024; Toy: 64 -> S/2=32, S/4=16
    patch_size: int = 8             # Toy: 8 -> pre-merge grid = 8x8
    spatial_merge_size: int = 2     # 官方: 2 (2x2 合并后送入 LLM)

    # --- 轻量 VLM 骨干配置（替代 Qwen3-VL 2B/4B，保留完全一致的接口与特征桥接） ---
    vision_dim: int = 64            # 官方 Qwen3-VL ViT: 1024/1152
    vision_layers: int = 4          # 官方: 24/27 层，取 [5, 11, 17, 23] 共 4 层
    vision_heads: int = 4
    llm_dim: int = 96               # 官方 Qwen3-VL-2B: 2048
    llm_layers: int = 2
    llm_heads: int = 4
    max_seq_len: int = 128

    # --- 像素解码器配置（严格对齐 configs/wevisone_vl_v1_decoder.json） ---
    hidden_dim: int = 64            # 官方: 192
    mask_feature_dim: int = 32      # 官方: 64
    stem_mid_dim: int = 32          # 官方: 128
    group_norm_groups: int = 8      # 官方: 32
    msda_encoder_layers: int = 2    # 官方: 3
    msda_num_levels: int = 4        # 官方: 4
    msda_num_points: int = 4        # 官方: 4
    num_fourier_freqs: int = 16     # 官方: 32
    transformer_heads: int = 4      # 官方: 8
    transformer_layers: int = 2     # 官方: 6
    transformer_ffn_dim: int = 256  # 官方: 768
    transformer_dropout: float = 0.0
    alpha_cascade_dim: int = 24     # 官方: 48
    alpha_cascade_blocks: int = 1   # 官方: 2

    # --- 可选 LoRA 配置（Paper Table 11: SFT-S3 对 LLM 使用 LoRA r=128, alpha=256） ---
    use_lora: bool = False
    lora_r: int = 8
    lora_alpha: float = 16.0

    # --- 视觉中间层提取索引 ---
    vision_feature_layers: Tuple[int, ...] = field(default=(0, 1, 2, 3))


def _group_norm(channels: int, groups: int) -> nn.GroupNorm:
    """安全构造 GroupNorm：自动向下找到能整除 channels 的最大组数（官方工具函数）。"""
    groups = min(int(groups), int(channels))
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


# =============================================================================
# 1. 可选轻量 LoRA 线性层（对应 Paper Table 11: SFT-S3 LLM LoRA 微调）
# =============================================================================
class LoRALinear(nn.Module):
    """极简 LoRA 封装：冻结原权重 W，仅训练低秩旁路 B @ A * (alpha / r)。

    官方/标准初始化细节：
    - A 用 Kaiming 均匀初始化，B 严格全零初始化，确保挂上 LoRA 初始瞬间输出严格不变。
    """

    def __init__(self, base_linear: nn.Linear, r: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base_linear
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        in_f, out_f = base_linear.in_features, base_linear.out_features
        self.lora_a = nn.Parameter(torch.empty(r, in_f))
        self.lora_b = nn.Parameter(torch.zeros(out_f, r))  # 零初始化保证初始等价
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., in_f] -> [..., out_f]
        base_out = self.base(x)
        lora_out = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scaling
        return base_out + lora_out


# =============================================================================
# 2. 极简 VLM 骨干（模拟 Qwen3-VL: Pre-Merge ViT + 2×2 Merger + Causal LLM）
# =============================================================================
class TinyViTEncoder(nn.Module):
    """极简 ViT 视觉编码器，支持导出 4 层 Pre-Merge 2D 特征图与 2×2 合并后的视觉 Token。"""

    def __init__(self, cfg: WeVisOneConfig) -> None:
        super().__init__()
        self.patch_size = cfg.patch_size
        self.spatial_merge_size = cfg.spatial_merge_size
        self.feature_layers = tuple(cfg.vision_feature_layers)
        grid_h = cfg.image_size // cfg.patch_size
        grid_w = cfg.image_size // cfg.patch_size
        d = cfg.vision_dim

        # Patch Embedding: [B, 3, S, S] -> [B, D_v, H_p, W_p]
        self.patch_embed = nn.Conv2d(3, d, kernel_size=cfg.patch_size, stride=cfg.patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, grid_h * grid_w, d) * 0.02)

        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d,
                    nhead=cfg.vision_heads,
                    dim_feedforward=d * 4,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(cfg.vision_layers)
            ]
        )

        # 2×2 Spatial Merger (对应 Qwen3-VL visual.merger):
        # 将 2×2 相邻 patch 拼成 4*D_v，再线性投影到 llm_dim
        merge_in = d * (cfg.spatial_merge_size ** 2)
        self.merger = nn.Sequential(
            nn.LayerNorm(merge_in),
            nn.Linear(merge_in, cfg.llm_dim),
            nn.GELU(),
            nn.Linear(cfg.llm_dim, cfg.llm_dim),
        )

    def forward(
        self, images: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor], Tuple[int, int]]:
        """
        Args:
            images: [B, 3, S, S]
        Returns:
            merged_tokens:  [B, (H_p/2)*(W_p/2), D_llm]  注入 LLM 的视觉 Token
            premerge_maps:  L 个 [B, D_v, H_p, W_p]      送入像素解码器的多级视觉特征
            grid_hw:        (H_p, W_p)
        """
        x = self.patch_embed(images)                      # [B, D_v, H_p, W_p]
        b, d, h_p, w_p = x.shape
        tokens = x.flatten(2).transpose(1, 2)             # [B, H_p*W_p, D_v]
        tokens = tokens + self.pos_embed                  # [B, H_p*W_p, D_v]

        premerge_maps: List[torch.Tensor] = []
        for idx, blk in enumerate(self.blocks):
            tokens = blk(tokens)                          # [B, H_p*W_p, D_v]
            if idx in self.feature_layers:
                # 还原为 2D 网格 [B, D_v, H_p, W_p] 供视觉特征适配器使用
                fmap = tokens.transpose(1, 2).reshape(b, d, h_p, w_p)
                premerge_maps.append(fmap)

        # 2×2 空间合并（Spatial Merge）
        m = self.spatial_merge_size
        fmap_last = tokens.transpose(1, 2).reshape(b, d, h_p, w_p)          # [B, D_v, H_p, W_p]
        # [B, D_v, H_p/m, m, W_p/m, m] -> [B, H_p/m, W_p/m, m*m*D_v]
        merged = (
            fmap_last.reshape(b, d, h_p // m, m, w_p // m, m)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(b, (h_p // m) * (w_p // m), m * m * d)
        )
        merged_tokens = self.merger(merged)               # [B, N_v, D_llm]
        return merged_tokens, premerge_maps, (h_p, w_p)


class TinyCausalLLM(nn.Module):
    """极简自回归语言模型，显式暴露 final_norm 之前的隐藏态（对齐官方 FinalHiddenCapture）。"""

    def __init__(self, cfg: WeVisOneConfig) -> None:
        super().__init__()
        d = cfg.llm_dim
        self.embed_tokens = nn.Embedding(cfg.vocab_size, d)
        self.pos_embed = nn.Parameter(torch.randn(1, cfg.max_seq_len, d) * 0.02)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d,
                    nhead=cfg.llm_heads,
                    dim_feedforward=d * 4,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(cfg.llm_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)

        if cfg.use_lora:
            self._inject_lora(r=cfg.lora_r, alpha=cfg.lora_alpha)

    def _inject_lora(self, r: int, alpha: float) -> None:
        """对每层 FFN 的 linear1 / linear2 注入 LoRA（演示 Paper Table 11 SFT-S3 策略）。"""
        for layer in self.layers:
            layer.linear1 = LoRALinear(layer.linear1, r=r, alpha=alpha)
            layer.linear2 = LoRALinear(layer.linear2, r=r, alpha=alpha)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            inputs_embeds:  [B, L, D_llm]
            attention_mask: [B, L] (1=有效, 0=padding)
        Returns:
            logits:          [B, L, Vocab]
            pre_norm_hidden: [B, L, D_llm]  final_norm 之前的隐藏态（官方 FinalHiddenCapture）
        """
        b, seq_len, _ = inputs_embeds.shape
        x = inputs_embeds + self.pos_embed[:, :seq_len, :]  # [B, L, D_llm]

        # 上三角因果掩码：True 表示被屏蔽（未来位置不可见）
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool),
            diagonal=1,
        )  # [L, L]
        # PyTorch TransformerEncoderLayer 的 src_key_padding_mask: True 表示被屏蔽
        pad_mask = attention_mask == 0  # [B, L]

        for layer in self.layers:
            x = layer(x, src_mask=causal_mask, src_key_padding_mask=pad_mask)  # [B, L, D_llm]

        # 官方源码细节（training/sft/model.py -> FinalHiddenCapture）：
        # 像素解码器的 <OBJ> 特征取自 final_norm 的输入，而不是 final_norm 之后！
        pre_norm_hidden = x                               # [B, L, D_llm]
        normed = self.final_norm(pre_norm_hidden)         # [B, L, D_llm]
        logits = self.lm_head(normed)                     # [B, L, Vocab]
        return logits, pre_norm_hidden


# =============================================================================
# 3. 多尺度可变形注意力（严格对齐官方 wevisone_vl/msda.py，纯 PyTorch 实现）
# =============================================================================
def multi_scale_deformable_attn_pytorch(
    value: torch.Tensor,
    spatial_shapes: torch.Tensor,
    sampling_locations: torch.Tensor,
    attention_weights: torch.Tensor,
) -> torch.Tensor:
    """基于 F.grid_sample 的纯 PyTorch 多尺度可变形注意力。

    Args:
        value:              [B, N_vis, H, D_h]
        spatial_shapes:     [L, 2]  每层的 (H_l, W_l)
        sampling_locations: [B, Q, H, L, K, 2]  归一化采样坐标 ∈ [0, 1] (x, y)
        attention_weights:  [B, Q, H, L, K]     每个采样点的注意力权重（L*K 维和为 1）
    Returns:
        output:             [B, Q, H * D_h]
    """
    b, _, num_heads, head_dim = value.shape
    _, num_queries, _, num_levels, num_points, _ = sampling_locations.shape

    split_sizes = [int(h) * int(w) for h, w in spatial_shapes.tolist()]
    value_levels = value.split(split_sizes, dim=1)  # L 个 [B, H_l*W_l, H, D_h]

    # F.grid_sample 要求坐标范围在 [-1, 1]，因此从 [0, 1] 线性映射：2 * loc - 1
    sampling_grids = sampling_locations.mul(2.0).sub(1.0)  # [B, Q, H, L, K, 2]

    sampled_per_level = []
    for level, (height, width) in enumerate(spatial_shapes.tolist()):
        # [B, H_l*W_l, H, D_h] -> [B*H, D_h, H_l, W_l]
        value_l = (
            value_levels[level]
            .permute(0, 2, 3, 1)
            .reshape(b * num_heads, head_dim, int(height), int(width))
        )
        # [B, Q, H, K, 2] -> [B*H, Q, K, 2]
        grid_l = (
            sampling_grids[:, :, :, level]
            .permute(0, 2, 1, 3, 4)
            .reshape(b * num_heads, num_queries, num_points, 2)
        )
        # 官方细节：强制 .float() 保证双线性采样精度，align_corners=False 与坐标映射一致
        sampled = F.grid_sample(
            value_l.float(),
            grid_l.float(),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )  # [B*H, D_h, Q, K]
        sampled_per_level.append(sampled)

    # 拼接 L 个层级：[B*H, D_h, Q, L, K] -> [B*H, D_h, Q, L*K]
    sampled_all = torch.stack(sampled_per_level, dim=-2).flatten(-2)
    # 注意力权重对齐：[B, Q, H, L, K] -> [B*H, 1, Q, L*K]
    weights = (
        attention_weights.permute(0, 2, 1, 3, 4)
        .reshape(b * num_heads, 1, num_queries, num_levels * num_points)
    )
    # 加权求和：[B*H, D_h, Q] -> [B, H*D_h, Q] -> [B, Q, H*D_h]
    output = (sampled_all * weights.float()).sum(-1)
    output = output.reshape(b, num_heads * head_dim, num_queries).transpose(1, 2)
    return output.to(dtype=value.dtype)


class MultiScaleDeformableAttention(nn.Module):
    """官方 MSDeformAttn（wevisone_vl/msda.py），支持 4D 参考框 (cx, cy, w, h) 引导采样。"""

    def __init__(
        self,
        embed_dim: int = 64,
        num_levels: int = 4,
        num_heads: int = 4,
        num_points: int = 4,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim={embed_dim} must be divisible by num_heads={num_heads}")
        self.embed_dim = int(embed_dim)
        self.num_levels = int(num_levels)
        self.num_heads = int(num_heads)
        self.num_points = int(num_points)

        self.sampling_offsets = nn.Linear(
            embed_dim, num_heads * num_levels * num_points * 2
        )
        self.attention_weights = nn.Linear(
            embed_dim, num_heads * num_levels * num_points
        )
        self.value_proj = nn.Linear(embed_dim, embed_dim)
        self.output_proj = nn.Linear(embed_dim, embed_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """官方工程关键细节：星形放射状偏置初始化（Deformable DETR 经典技巧）。

        为什么这么写？
        - 若偏移量随机初始化，初期采样点会乱飞到框外；
        - 把 weight 置零、bias 初始化为沿 H 个方向由近及远（×1, ×2, ..., ×K）均匀分布，
          保证训练第 0 步就能围绕参考框中心均匀覆盖整个物体区域！
        """
        nn.init.zeros_(self.sampling_offsets.weight)
        theta = torch.arange(self.num_heads, dtype=torch.float32) * (
            2.0 * math.pi / self.num_heads
        )
        grid = torch.stack([theta.cos(), theta.sin()], dim=-1)          # [H, 2]
        grid = grid / grid.abs().amax(dim=-1, keepdim=True)             # 投影到单位正方形边界
        grid = grid.view(self.num_heads, 1, 1, 2).repeat(
            1, self.num_levels, self.num_points, 1
        )  # [H, L, K, 2]
        for pt in range(self.num_points):
            grid[:, :, pt] *= pt + 1
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(grid.flatten())
        nn.init.zeros_(self.attention_weights.weight)
        nn.init.zeros_(self.attention_weights.bias)
        nn.init.xavier_uniform_(self.value_proj.weight)
        nn.init.zeros_(self.value_proj.bias)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(
        self,
        query: torch.Tensor,
        reference_points: torch.Tensor,
        input_flatten: torch.Tensor,
        spatial_shapes: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            query:            [B, Q, D]
            reference_points: [B, Q, L, 4]  (cx, cy, w, h) 归一化参考框
            input_flatten:    [B, N_vis, D] 视觉记忆 M
            spatial_shapes:   [L, 2]
        Returns:
            output:           [B, Q, D]
        """
        b, num_queries, _ = query.shape
        _, input_len, _ = input_flatten.shape

        value = self.value_proj(input_flatten).view(
            b, input_len, self.num_heads, self.embed_dim // self.num_heads
        )  # [B, N_vis, H, D_h]

        offsets = self.sampling_offsets(query).view(
            b, num_queries, self.num_heads, self.num_levels, self.num_points, 2
        )  # [B, Q, H, L, K, 2]

        weights = (
            self.attention_weights(query)
            .view(b, num_queries, self.num_heads, self.num_levels * self.num_points)
            .softmax(dim=-1)
            .view(b, num_queries, self.num_heads, self.num_levels, self.num_points)
        )  # [B, Q, H, L, K]

        # 框引导采样位置公式（Paper §3.2.2 & msda.py L143-150）：
        # loc = (cx, cy) + (offset / K) * (w, h) * 0.5
        # 这样初始最大偏置 (offset = ±K) 恰好落在预测框的四条边界上！
        locations = (
            reference_points[:, :, None, :, None, :2]
            + offsets
            / float(self.num_points)
            * reference_points[:, :, None, :, None, 2:]
            * 0.5
        )  # [B, Q, H, L, K, 2]

        output = multi_scale_deformable_attn_pytorch(
            value, spatial_shapes, locations, weights
        )  # [B, Q, D]
        return self.output_proj(output.to(dtype=query.dtype))


# =============================================================================
# 4. Visual Feature Adapter（对应 Paper §3.2.1 Eq. 1-2 & SameScaleMSDAEncoder）
# =============================================================================
class PositionEmbeddingSine2D(nn.Module):
    """DETR/DINO 标准 2D 正弦余弦位置编码 P_2D ∈ R^{d × H_p × W_p}。"""

    def __init__(self, hidden_dim: int, temperature: float = 10000.0) -> None:
        super().__init__()
        if hidden_dim % 2 != 0:
            raise ValueError("hidden_dim must be even")
        self.num_pos_feats = hidden_dim // 2
        self.temperature = float(temperature)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        # feature: [B, D, H, W] -> pos: [B, D, H, W]
        b, _, h, w = feature.shape
        y = (torch.arange(h, device=feature.device, dtype=torch.float32) + 0.5) / max(float(h), 1.0) * (2.0 * math.pi)
        x = (torch.arange(w, device=feature.device, dtype=torch.float32) + 0.5) / max(float(w), 1.0) * (2.0 * math.pi)
        yy, xx = torch.meshgrid(y, x, indexing="ij")  # [H, W], [H, W]

        dim_t = torch.arange(self.num_pos_feats, device=feature.device, dtype=torch.float32)
        dim_t = self.temperature ** (2.0 * torch.div(dim_t, 2, rounding_mode="floor") / self.num_pos_feats)

        pos_x = xx[..., None] / dim_t  # [H, W, D/2]
        pos_y = yy[..., None] / dim_t  # [H, W, D/2]
        pos_x = torch.stack([pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()], dim=-1).flatten(-2)
        pos_y = torch.stack([pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()], dim=-1).flatten(-2)
        pos = torch.cat([pos_y, pos_x], dim=-1)  # [H, W, D]
        return pos.permute(2, 0, 1).unsqueeze(0).expand(b, -1, -1, -1).to(feature.dtype)


class SpatialConvEncoderLayer(nn.Module):
    """线性复杂度空间混合层（Paper Eq. 2）：DWConv3x3 -> GELU -> PWConv1x1 -> LN -> FFN -> LN。"""

    def __init__(self, cfg: WeVisOneConfig) -> None:
        super().__init__()
        d = cfg.hidden_dim
        self.depthwise = nn.Conv2d(d, d, kernel_size=3, padding=1, groups=d, bias=False)
        self.pointwise = nn.Conv2d(d, d, kernel_size=1, bias=False)
        self.norm1 = nn.LayerNorm(d)
        self.linear1 = nn.Linear(d, cfg.transformer_ffn_dim)
        self.linear2 = nn.Linear(cfg.transformer_ffn_dim, d)
        self.dropout = nn.Dropout(cfg.transformer_dropout)
        self.norm2 = nn.LayerNorm(d)

    def forward(
        self,
        src: torch.Tensor,
        pos: torch.Tensor,
        spatial_shapes: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            src:            [B, L*H_p*W_p, d]
            pos:            [B, L*H_p*W_p, d]  (E_l = P_2D + e_l)
            spatial_shapes: [L, 2]
        Returns:
            out:            [B, L*H_p*W_p, d]
        """
        sizes = [int(h) * int(w) for h, w in spatial_shapes.tolist()]
        mixed = []
        # Paper Eq. (2): 对每层特征加上 E_l 后做深度可分离卷积
        for tokens, (h, w) in zip((src + pos).split(sizes, dim=1), spatial_shapes.tolist()):
            feat = tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[-1], int(h), int(w))  # [B, d, H, W]
            feat = self.pointwise(F.gelu(self.depthwise(feat)))                                       # [B, d, H, W]
            mixed.append(feat.flatten(2).transpose(1, 2))                                             # [B, H*W, d]

        # Post-LN 残差（严格对齐官方 mask_decoder.py L192-194）
        src = self.norm1(src + self.dropout(torch.cat(mixed, dim=1)))  # [B, L*H*W, d]
        ffn = self.linear2(F.gelu(self.linear1(src)))                  # [B, L*H*W, d]
        return self.norm2(src + self.dropout(ffn))                     # [B, L*H*W, d]


class SameScaleMSDAEncoder(nn.Module):
    """Visual Feature Adapter（Paper §3.2.1 Eq. 1-2）：将 4 层 ViT 特征组织为共享视觉记忆 M。"""

    def __init__(self, visual_in_dims: Sequence[int], cfg: WeVisOneConfig) -> None:
        super().__init__()
        d = cfg.hidden_dim
        # Paper Eq. (1): W_l F_l，官方额外配了 GroupNorm 稳定跨层特征尺度
        self.input_proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(int(c), d, kernel_size=1, bias=False),
                    _group_norm(d, cfg.group_norm_groups),
                )
                for c in visual_in_dims
            ]
        )
        self.position = PositionEmbeddingSine2D(d)
        self.level_embed = nn.Parameter(torch.empty(len(visual_in_dims), d))
        nn.init.normal_(self.level_embed, std=0.02)
        self.layers = nn.ModuleList(
            [SpatialConvEncoderLayer(cfg) for _ in range(cfg.msda_encoder_layers)]
        )

    def forward(
        self, features: Sequence[torch.Tensor]
    ) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]:
        """
        Args:
            features: L 个 [1, C_vis, H_p, W_p]
        Returns:
            maps:           L 个 [1, d, H_p, W_p]   供后续 FPN 融合
            memory:         [1, L*H_p*W_p, d]       供 Deformable Cross-Attention 查询
            spatial_shapes: [L, 2]
        """
        projected = [proj(f) for proj, f in zip(self.input_proj, features)]  # L × [1, d, H_p, W_p]
        spatial_shapes = torch.tensor(
            [[int(x.shape[-2]), int(x.shape[-1])] for x in projected],
            device=projected[0].device,
            dtype=torch.int32,
        )  # [L, 2]

        src = torch.cat([f.flatten(2).transpose(1, 2) for f in projected], dim=1)  # [1, L*H_p*W_p, d]
        pos_parts = []
        for level, f in enumerate(projected):
            # Paper Eq. (1): E_l = P_2D + e_l
            pos_l = self.position(f) + self.level_embed[level][None, :, None, None]  # [1, d, H_p, W_p]
            pos_parts.append(pos_l.flatten(2).transpose(1, 2))                       # [1, H_p*W_p, d]
        pos = torch.cat(pos_parts, dim=1)                                            # [1, L*H_p*W_p, d]

        memory = src
        for layer in self.layers:
            memory = layer(memory, pos, spatial_shapes)  # [1, L*H_p*W_p, d]

        split_sizes = [int(h) * int(w) for h, w in spatial_shapes.tolist()]
        maps = [
            chunk.transpose(1, 2).reshape(chunk.shape[0], chunk.shape[-1], int(h), int(w))
            for chunk, (h, w) in zip(memory.split(split_sizes, dim=1), spatial_shapes.tolist())
        ]  # L × [1, d, H_p, W_p]
        return maps, memory, spatial_shapes


# =============================================================================
# 5. Box-Guided Query Decoder（对应 Paper §3.2.2 & MaskQueryBuilder / DINOMaskDecoder）
# =============================================================================
class FourierPE1D(nn.Module):
    """固定倍频 1D 傅里叶编码（2^0, 2^1, ..., 2^{F-1}）。"""

    def __init__(self, num_freqs: int) -> None:
        super().__init__()
        self.register_buffer(
            "frequencies",
            2.0 ** torch.arange(num_freqs, dtype=torch.float32),
            persistent=False,
        )

    @property
    def out_dim(self) -> int:
        return 2 * int(self.frequencies.numel())

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        # values: [Q] -> [Q, 2*num_freqs]
        phase = 2.0 * math.pi * values[..., None].float() * self.frequencies
        return torch.cat([phase.sin(), phase.cos()], dim=-1).to(values.dtype)


class BoxFourierEncoder(nn.Module):
    """官方框位置编码器：对 (x1, y1, 0.2*log(w)+0.5, 0.2*log(h)+0.5) 做傅里叶编码 + MLP。"""

    def __init__(self, hidden_dim: int, num_freqs: int) -> None:
        super().__init__()
        self.pe = FourierPE1D(num_freqs)
        self.mlp = nn.Sequential(
            nn.Linear(4 * self.pe.out_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, boxes_xyxy: torch.Tensor) -> torch.Tensor:
        # boxes_xyxy: [Q, 4] -> [Q, d]
        x1, y1, x2, y2 = boxes_xyxy.unbind(-1)
        width = (x2 - x1).clamp_min(1e-6)   # 防 log(0) -> -inf
        height = (y2 - y1).clamp_min(1e-6)
        encoded_w = 0.2 * width.log() + 0.5
        encoded_h = 0.2 * height.log() + 0.5
        encoded = torch.cat(
            [self.pe(x1), self.pe(y1), self.pe(encoded_w), self.pe(encoded_h)],
            dim=-1,
        )  # [Q, 8*num_freqs]
        return self.mlp(encoded)  # [Q, d]


class MaskQueryBuilder(nn.Module):
    """将 VLM 的 <OBJ> 隐藏态与预测框合成为解码器的 (content_query, pos_query)。"""

    def __init__(self, llm_dim: int, hidden_dim: int, num_freqs: int) -> None:
        super().__init__()
        self.content_proj = nn.Linear(llm_dim, hidden_dim)
        self.box_position = BoxFourierEncoder(hidden_dim, num_freqs)
        # 官方细节：content 和 position 各自独立做 LayerNorm，保证二者量纲一致
        self.content_norm = nn.LayerNorm(hidden_dim)
        self.position_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self, t_seg: torch.Tensor, boxes_xyxy: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # t_seg: [Q, D_llm], boxes_xyxy: [Q, 4] -> content: [Q, d], position: [Q, d]
        content = self.content_norm(self.content_proj(t_seg))
        position = self.position_norm(self.box_position(boxes_xyxy))
        return content, position


def boxes_xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    """将归一化 [x1, y1, x2, y2] 转为 Deformable Attention 参考框 [cx, cy, w, h]。"""
    boxes = boxes.clamp(0.0, 1.0)
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack(
        [
            (x1 + x2) * 0.5,
            (y1 + y2) * 0.5,
            (x2 - x1).clamp_min(1e-4),
            (y2 - y1).clamp_min(1e-4),
        ],
        dim=-1,
    )  # [..., 4]


class DINODecoderLayer(nn.Module):
    """单层框引导可变形解码器：Self-Attn -> Multi-Scale Deformable Cross-Attn -> FFN。"""

    def __init__(self, cfg: WeVisOneConfig) -> None:
        super().__init__()
        d = cfg.hidden_dim
        self.self_attn = nn.MultiheadAttention(
            d, cfg.transformer_heads, dropout=cfg.transformer_dropout, batch_first=True
        )
        self.cross_attn = MultiScaleDeformableAttention(
            embed_dim=d,
            num_levels=cfg.msda_num_levels,
            num_heads=cfg.transformer_heads,
            num_points=cfg.msda_num_points,
        )
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.norm3 = nn.LayerNorm(d)
        self.linear1 = nn.Linear(d, cfg.transformer_ffn_dim)
        self.linear2 = nn.Linear(cfg.transformer_ffn_dim, d)
        self.dropout = nn.Dropout(cfg.transformer_dropout)

    def forward(
        self,
        target: torch.Tensor,
        query_pos: torch.Tensor,
        references: torch.Tensor,
        memory: torch.Tensor,
        spatial_shapes: torch.Tensor,
    ) -> torch.Tensor:
        # Paper §3.2.2: Self-Attn 中 q+p 作为 Q 和 K，纯 q 作为 V
        qk = target + query_pos                                                 # [1, Q, d]
        self_out = self.self_attn(qk, qk, target, need_weights=False)[0]        # [1, Q, d]
        target = self.norm1(target + self.dropout(self_out))                    # [1, Q, d]

        # Cross-Attn: 使用参考框 r_i 从视觉记忆 M 中自适应采样特征
        cross_out = self.cross_attn(
            target + query_pos, references, memory, spatial_shapes
        )  # [1, Q, d]
        target = self.norm2(target + self.dropout(cross_out))                   # [1, Q, d]

        ffn = self.linear2(F.gelu(self.linear1(target)))                        # [1, Q, d]
        return self.norm3(target + self.dropout(ffn))                           # [1, Q, d]


class DINOMaskDecoder(nn.Module):
    """堆叠 N_dec 层 DINODecoderLayer，输出精细化后的实例 Query q_tilde。"""

    def __init__(self, cfg: WeVisOneConfig) -> None:
        super().__init__()
        self.num_levels = cfg.msda_num_levels
        self.layers = nn.ModuleList(
            [DINODecoderLayer(cfg) for _ in range(cfg.transformer_layers)]
        )

    def forward(
        self,
        target: torch.Tensor,
        query_pos: torch.Tensor,
        boxes_xyxy: torch.Tensor,
        memory: torch.Tensor,
        spatial_shapes: torch.Tensor,
    ) -> torch.Tensor:
        # boxes_xyxy: [Q, 4] -> references: [1, Q, L, 4]
        references = boxes_xyxy_to_cxcywh(boxes_xyxy)
        references = references[None, :, None].expand(target.shape[0], -1, self.num_levels, -1)
        for layer in self.layers:
            target = layer(target, query_pos, references, memory, spatial_shapes)  # [1, Q, d]
        return target


# =============================================================================
# 6. Instance-Conditioned Dense Prediction（对应 Paper §3.2.3 Eq. 3-8）
# =============================================================================
class SameScaleFPN(nn.Module):
    """Paper Eq. (3): 自顶向下融合同分辨率的多层 ViT 特征 {X_l^(T)}。"""

    def __init__(self, hidden_dim: int, num_levels: int, gn_groups: int) -> None:
        super().__init__()
        self.lateral = nn.ModuleList(
            [nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1, bias=False) for _ in range(num_levels)]
        )
        self.output = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
                    _group_norm(hidden_dim, gn_groups),
                    nn.GELU(),
                )
                for _ in range(num_levels - 1)
            ]
        )

    def forward(self, features: Sequence[torch.Tensor]) -> torch.Tensor:
        # features: L × [1, d, H_p, W_p] -> G_1: [1, d, H_p, W_p]
        fused = self.lateral[-1](features[-1])
        out_idx = 0
        for level in range(len(features) - 2, -1, -1):
            fused = fused + self.lateral[level](features[level])
            fused = self.output[out_idx](fused)
            out_idx += 1
        return fused


class PixelShuffleStage(nn.Module):
    """2× 亚像素卷积上采样模块（3×3 Conv -> PixelShuffle(2) -> GELU）。"""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_dim, out_dim * 4, kernel_size=3, padding=1)
        self.shuffle = nn.PixelShuffle(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B, C_in, H, W] -> [B, C_out, 2H, 2W]
        return F.gelu(self.shuffle(self.conv(x)))


class ResidualPixelShuffleStage(nn.Module):
    """官方工程细节：双线性 2× 上采样基底 + 零初始化的亚像素残差分支。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels * 4, kernel_size=3, padding=1)
        self.shuffle = nn.PixelShuffle(2)
        # 零初始化：初始时刻严格退化为干净的双线性 2× 上采样，消除棋盘伪影
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return base + self.shuffle(self.conv(x))


class ShallowImageStem(nn.Module):
    """Paper Eq. (4) 中的 CNN(I)：两层 3×3 浅层卷积提取高频颜色与边缘细节，输出 S/2 分辨率。"""

    def __init__(self, out_dim: int, mid_dim: int, gn_groups: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, mid_dim, kernel_size=3, stride=2, padding=1, bias=False),
            _group_norm(mid_dim, gn_groups),
            nn.GELU(),
            nn.Conv2d(mid_dim, out_dim, kernel_size=3, stride=1, padding=1, bias=False),
            _group_norm(out_dim, gn_groups),
            nn.GELU(),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        # [1, 3, S, S] -> [1, d_mask, S/2, S/2]
        return self.net(image)


class AdditivePixelFusion(nn.Module):
    """Paper §3.2.3 Eq. (3)-(4)：将 FPN 语义特征上采样至 S/2，与浅层 RGB 特征逐元素相加。"""

    def __init__(self, cfg: WeVisOneConfig) -> None:
        super().__init__()
        d = cfg.hidden_dim
        mask_dim = cfg.mask_feature_dim
        groups = cfg.group_norm_groups

        self.fpn = SameScaleFPN(d, cfg.msda_num_levels, groups)
        self.upsample = nn.Sequential(
            PixelShuffleStage(d, d),
            PixelShuffleStage(d, mask_dim),
        )
        self.s2_upsample = ResidualPixelShuffleStage(mask_dim)
        self.cnn = ShallowImageStem(mask_dim, cfg.stem_mid_dim, groups)
        self.fpn_proj = nn.Conv2d(mask_dim, mask_dim, kernel_size=1, bias=False)
        self.cnn_proj = nn.Conv2d(mask_dim, mask_dim, kernel_size=1, bias=False)
        self.smooth = nn.Sequential(
            _group_norm(mask_dim, groups),
            nn.GELU(),
            nn.Conv2d(mask_dim, mask_dim, kernel_size=3, padding=1, bias=False),
        )

    def forward(
        self, image: torch.Tensor, encoded_levels: Sequence[torch.Tensor]
    ) -> torch.Tensor:
        """
        Args:
            image:          [1, 3, S, S]
            encoded_levels: 4 × [1, d, H_p, W_p]
        Returns:
            pixel_feature P: [1, d_mask, S/2, S/2]
        """
        fpn = self.upsample(self.fpn(encoded_levels))  # [1, d_mask, 4*H_p, 4*W_p]
        cnn = self.cnn(image)                          # [1, d_mask, S/2, S/2]

        # 对齐到 S/4，再经 ResidualPixelShuffleStage 上采样 2× 到 S/2（与官方完全一致）
        target_hw = (max(1, cnn.shape[-2] // 2), max(1, cnn.shape[-1] // 2))  # (S/4, S/4)
        if tuple(fpn.shape[-2:]) != target_hw:
            fpn = F.interpolate(
                fpn.float(), size=target_hw, mode="bilinear", align_corners=False
            ).to(dtype=fpn.dtype)  # [1, d_mask, S/4, S/4]

        fused = self.smooth(self.fpn_proj(fpn))        # [1, d_mask, S/4, S/4]
        fused = self.s2_upsample(fused)                # [1, d_mask, S/2, S/2]
        # Paper Eq. (4): P = Up(G_1) + CNN(I)
        return fused + self.cnn_proj(cnn)              # [1, d_mask, S/2, S/2]


class DynamicMaskPredictor(nn.Module):
    """Paper Eq. (5): 由实例 Query q_tilde 动态生成 1×1 卷积核与偏置，预测 S/2 粗掩码 M^(0)。"""

    def __init__(self, hidden_dim: int, mask_dim: int) -> None:
        super().__init__()
        self.kernel = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, mask_dim + 1),
        )

    def forward(self, queries: torch.Tensor, pixel_feature: torch.Tensor) -> torch.Tensor:
        """
        Args:
            queries:       [Q, d]
            pixel_feature: [1, d_mask, S/2, S/2]
        Returns:
            coarse_logits: [Q, S/2, S/2]
        """
        params = self.kernel(queries)                  # [Q, d_mask + 1]
        kernels, bias = params[:, :-1], params[:, -1]  # [Q, d_mask], [Q]
        # Paper Eq. (5): M_i = k_i^T P + beta_i
        return torch.einsum("qc,chw->qhw", kernels, pixel_feature[0]) + bias[:, None, None]


class AlphaResidualBlock(nn.Module):
    """Pre-Activation 残差卷积块 f_rc^(j)（GN -> GELU -> Conv3x3 -> GN -> GELU -> Conv3x3）。"""

    def __init__(self, channels: int, gn_groups: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _group_norm(channels, gn_groups),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            _group_norm(channels, gn_groups),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class FullCanvasAlphaCascadeHead(nn.Module):
    """Paper §3.2.3 Eq. (6)-(8): 全画幅三阶段（S/4 -> S/2 -> S/1）Alpha 级联细化头。

    官方源码核心工程细节：
    1. 所有 3 个残差输出层 output_s4 / output_s2 / output_s1 全部零初始化，
       确保初始时刻级联细化严格恒等于上采样后的粗掩码；
    2. FiLM 调制使用 0.1 阻尼系数：feature * (1 + 0.1 * tanh(scale)) + 0.1 * bias；
    3. 传入下一阶段卷积的是上一阶段概率 sigmoid(prev_logits)，而残差相加在 Logit 空间完成。
    """

    def __init__(self, cfg: WeVisOneConfig) -> None:
        super().__init__()
        mask_dim = cfg.mask_feature_dim
        hidden = cfg.hidden_dim
        ch = cfg.alpha_cascade_dim
        groups = min(cfg.group_norm_groups, ch)
        blocks = cfg.alpha_cascade_blocks

        def project(in_ch: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_ch, ch, kernel_size=3, padding=1, bias=False),
                _group_norm(ch, groups),
                nn.GELU(),
            )

        def residual_stack() -> nn.Sequential:
            return nn.Sequential(*[AlphaResidualBlock(ch, groups) for _ in range(blocks)])

        self.semantic = project(mask_dim)
        self.rgb_s4 = project(3)
        self.rgb_s2 = project(3)
        self.rgb_s1 = project(3)
        self.coarse_s4 = project(1)
        self.coarse_s2 = project(1)
        self.previous_s2 = project(1)
        self.previous_s1 = project(1)

        self.fuse_s4 = nn.Conv2d(3 * ch, ch, kernel_size=1, bias=False)
        self.blocks_s4 = residual_stack()
        self.up_s4_to_s2 = nn.ConvTranspose2d(ch, ch, kernel_size=4, stride=2, padding=1, bias=False)

        self.fuse_s2 = nn.Conv2d(5 * ch, ch, kernel_size=1, bias=False)
        self.blocks_s2 = residual_stack()
        self.up_s2_to_s1 = nn.ConvTranspose2d(ch, ch, kernel_size=4, stride=2, padding=1, bias=False)

        self.fuse_s1 = nn.Conv2d(4 * ch, ch, kernel_size=1, bias=False)
        self.blocks_s1 = residual_stack()

        self.query_s4 = nn.Linear(hidden, 2 * ch)
        self.query_s2 = nn.Linear(hidden, 2 * ch)
        self.query_s1 = nn.Linear(hidden, 2 * ch)

        self.output_s4 = nn.Conv2d(ch, 1, kernel_size=1)
        self.output_s2 = nn.Conv2d(ch, 1, kernel_size=1)
        self.output_s1 = nn.Conv2d(ch, 1, kernel_size=1)
        for out_conv in (self.output_s4, self.output_s2, self.output_s1):
            nn.init.zeros_(out_conv.weight)
            nn.init.zeros_(out_conv.bias)

    @staticmethod
    def _resize(x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        if tuple(x.shape[-2:]) == tuple(size):
            return x
        return F.interpolate(x.float(), size=size, mode="bilinear", align_corners=False).to(x.dtype)

    @staticmethod
    def _condition(feature: torch.Tensor, queries: torch.Tensor, affine: nn.Linear) -> torch.Tensor:
        # Paper Eq. (7) + 官方 0.1 阻尼细节（mask_decoder.py L601-604）
        scale, bias = affine(queries).chunk(2, dim=-1)  # [Q, ch], [Q, ch]
        return (
            feature * (1.0 + 0.1 * scale.tanh()[:, :, None, None])
            + 0.1 * bias[:, :, None, None]
        )  # [Q, ch, H, W]

    def forward(
        self,
        image: torch.Tensor,
        pixel_feature: torch.Tensor,
        queries: torch.Tensor,
        coarse_logits: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            image:         [1, 3, S, S]
            pixel_feature: [1, d_mask, S/2, S/2]
            queries:       [Q, d]
            coarse_logits: [Q, S/2, S/2]
        Returns:
            logits_s1:     [Q, S, S]      全分辨率最终预测
            logits_s2:     [Q, S/2, S/2]  中间尺度辅助预测（mask_logits_aux）
        """
        q = int(queries.shape[0])
        s2_hw = (int(coarse_logits.shape[-2]), int(coarse_logits.shape[-1]))
        s1_hw = (int(image.shape[-2]), int(image.shape[-1]))
        s4_hw = (max(1, s2_hw[0] // 2), max(1, s2_hw[1] // 2))

        # --- Stage 1: S/4 ---
        semantic_s2 = self.semantic(pixel_feature)                     # [1, ch, S/2, S/2]
        semantic_s4 = self._resize(semantic_s2, s4_hw)                 # [1, ch, S/4, S/4]
        rgb_s4 = self.rgb_s4(self._resize(image, s4_hw))               # [1, ch, S/4, S/4]
        coarse_s4 = self._resize(coarse_logits[:, None], s4_hw)[:, 0]  # [Q, S/4, S/4]

        feat_s4 = self.fuse_s4(
            torch.cat(
                [
                    semantic_s4.expand(q, -1, -1, -1),
                    rgb_s4.expand(q, -1, -1, -1),
                    self.coarse_s4(coarse_s4[:, None].to(semantic_s4.dtype)),
                ],
                dim=1,
            )
        )  # [Q, ch, S/4, S/4]
        feat_s4 = self.blocks_s4(self._condition(feat_s4, queries, self.query_s4))
        logits_s4 = coarse_s4.float() + self.output_s4(feat_s4)[:, 0].float()  # [Q, S/4, S/4]

        # --- Stage 2: S/2 ---
        rgb_s2 = self.rgb_s2(self._resize(image, s2_hw))               # [1, ch, S/2, S/2]
        prev_s2 = self._resize(logits_s4[:, None], s2_hw)              # [Q, 1, S/2, S/2]
        feat_s2 = self.fuse_s2(
            torch.cat(
                [
                    self.up_s4_to_s2(feat_s4),
                    semantic_s2.expand(q, -1, -1, -1),
                    rgb_s2.expand(q, -1, -1, -1),
                    self.coarse_s2(coarse_logits[:, None].to(semantic_s2.dtype)),
                    self.previous_s2(prev_s2.sigmoid().to(semantic_s2.dtype)),
                ],
                dim=1,
            )
        )  # [Q, ch, S/2, S/2]
        feat_s2 = self.blocks_s2(self._condition(feat_s2, queries, self.query_s2))
        logits_s2 = coarse_logits.float() + self.output_s2(feat_s2)[:, 0].float()  # [Q, S/2, S/2]

        # --- Stage 3: S/1 (全分辨率) ---
        semantic_s1 = self._resize(semantic_s2, s1_hw)                 # [1, ch, S, S]
        rgb_s1 = self.rgb_s1(image)                                    # [1, ch, S, S]
        prev_s1 = self._resize(logits_s2[:, None], s1_hw)              # [Q, 1, S, S]
        feat_s1 = self.fuse_s1(
            torch.cat(
                [
                    self.up_s2_to_s1(feat_s2),
                    semantic_s1.expand(q, -1, -1, -1),
                    rgb_s1.expand(q, -1, -1, -1),
                    self.previous_s1(prev_s1.sigmoid().to(semantic_s1.dtype)),
                ],
                dim=1,
            )
        )  # [Q, ch, S, S]
        feat_s1 = self.blocks_s1(self._condition(feat_s1, queries, self.query_s1))
        logits_s1 = prev_s1[:, 0].float() + self.output_s1(feat_s1)[:, 0].float()  # [Q, S, S]
        return logits_s1, logits_s2


class WeVisOneMaskDecoder(nn.Module):
    """完整 WeVisOne-VL 像素解码器（严格对齐官方 wevisone_vl/mask_decoder.py）。"""

    def __init__(self, visual_in_dims: Sequence[int], llm_dim: int, cfg: WeVisOneConfig) -> None:
        super().__init__()
        self.visual_encoder = SameScaleMSDAEncoder(visual_in_dims, cfg)
        self.query_builder = MaskQueryBuilder(llm_dim, cfg.hidden_dim, cfg.num_fourier_freqs)
        self.transformer = DINOMaskDecoder(cfg)
        self.pixel_fusion = AdditivePixelFusion(cfg)
        self.mask_predictor = DynamicMaskPredictor(cfg.hidden_dim, cfg.mask_feature_dim)
        self.highres_refine = FullCanvasAlphaCascadeHead(cfg)

    def decode(
        self,
        image: torch.Tensor,
        visual_features_2d: Sequence[torch.Tensor],
        t_seg: torch.Tensor,
        boxes01: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """单图前向解码（支持同时解码 Q 个 <OBJ> 实例）。

        Args:
            image:              [1, 3, S, S]
            visual_features_2d: L 个 [1, C_vis, H_p, W_p]
            t_seg:              [Q, D_llm]
            boxes01:            [Q, 4] 归一化 xyxy
        Returns:
            dict:
              - mask_logits:        [Q, S, S]     S/1 最终全分辨率 logits
              - mask_logits_aux:    [Q, S/2, S/2] S/2 级联辅助 logits
              - mask_logits_coarse: [Q, S/2, S/2] S/2 动态卷积粗 logits
        """
        # 官方工程细节：像素解码器强制 FP32 执行，禁用混合精度 autocast
        with torch.autocast(device_type=image.device.type, enabled=False):
            img_f = image.float()
            feats_f = [f.float() for f in visual_features_2d]
            t_seg_f = t_seg.float()
            boxes_f = boxes01.float()

            encoded, memory, shapes = self.visual_encoder(feats_f)      # L×[1,d,Hp,Wp], [1,N,d]
            content, query_pos = self.query_builder(t_seg_f, boxes_f)   # [Q, d], [Q, d]
            queries = self.transformer(
                content.unsqueeze(0),
                query_pos.unsqueeze(0),
                boxes_f,
                memory,
                shapes,
            ).squeeze(0)  # [Q, d]

            pixel_feature = self.pixel_fusion(img_f, encoded)           # [1, d_mask, S/2, S/2]
            coarse_logits = self.mask_predictor(queries, pixel_feature) # [Q, S/2, S/2]
            logits_s1, logits_s2 = self.highres_refine(
                img_f, pixel_feature, queries, coarse_logits
            )  # [Q, S, S], [Q, S/2, S/2]
            return {
                "mask_logits": logits_s1,
                "mask_logits_aux": logits_s2,
                "mask_logits_coarse": coarse_logits,
            }

    def forward(
        self,
        image: torch.Tensor,
        visual_features_2d: Sequence[torch.Tensor],
        t_seg: torch.Tensor,
        boxes01: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        return self.decode(image, visual_features_2d, t_seg, boxes01)


# =============================================================================
# 7. 完整 WeVisOne-VL 统一模型（VLM + Pixel Decoder + 课程冻结控制）
# =============================================================================
class WeVisOneVL(nn.Module):
    """端到端 WeVisOne-VL 极简统一模型。"""

    def __init__(self, cfg: WeVisOneConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.vision = TinyViTEncoder(cfg)
        self.llm = TinyCausalLLM(cfg)
        self.mask_decoder = WeVisOneMaskDecoder(
            visual_in_dims=[cfg.vision_dim] * cfg.msda_num_levels,
            llm_dim=cfg.llm_dim,
            cfg=cfg,
        )

    def configure_trainable_stage(self, stage: str) -> None:
        """按论文 Section 4.1 & Appendix B 精确控制各阶段可训练参数。

        - "sft_s1":       冻结 ViT + Merger + MaskDecoder，只训 LLM（Task Alignment）
        - "sft_s3_joint": 解冻 VLM + MaskDecoder；若启用 LoRA，则只训 LLM 的 LoRA/Embed/Head
        - "matting_ft":   冻结整个 VLM，仅微调 MaskDecoder（含 highres_refine）
        """
        if stage == "sft_s1":
            self.vision.requires_grad_(False)
            self.llm.requires_grad_(True)
            self.mask_decoder.requires_grad_(False)
        elif stage == "sft_s3_joint":
            self.vision.requires_grad_(True)
            self.mask_decoder.requires_grad_(True)
            if self.cfg.use_lora:
                # Paper Table 11: SFT-S3 对 LLM 使用 LoRA，同时保留 token embeddings & lm_head 可训
                self.llm.requires_grad_(False)
                self.llm.embed_tokens.requires_grad_(True)
                self.llm.lm_head.requires_grad_(True)
                self.llm.final_norm.requires_grad_(True)
                for name, param in self.llm.named_parameters():
                    if "lora_" in name:
                        param.requires_grad_(True)
            else:
                self.llm.requires_grad_(True)
        elif stage == "matting_ft":
            # Paper §4.1 & Appendix B.2: 抠图微调阶段彻底冻结 VLM，保护已学好的定位能力
            self.vision.requires_grad_(False)
            self.llm.requires_grad_(False)
            self.mask_decoder.requires_grad_(True)
        else:
            raise ValueError(f"Unknown stage: {stage}")

    def _build_multimodal_embeds(
        self, images: torch.Tensor, input_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """将 ViT 2×2 合并后的视觉 Token 精确替换到 `<IMG>` 占位位置。"""
        visual_tokens, premerge_maps, _ = self.vision(images)       # [B, N_v, D_llm], L×[B, D_v, Hp, Wp]
        embeds = self.llm.embed_tokens(input_ids).clone()           # [B, L, D_llm] (clone 防原地修改报错)
        img_mask = input_ids == self.cfg.img_token_id               # [B, L]
        # 逐样本把 N_v 个视觉 token 填入 <IMG> 槽位
        for b in range(images.shape[0]):
            slots = torch.nonzero(img_mask[b], as_tuple=False).squeeze(-1)
            embeds[b, slots] = visual_tokens[b, : slots.numel()]
        return embeds, premerge_maps

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        obj_positions: Optional[List[Optional[torch.Tensor]]] = None,
        obj_boxes: Optional[List[Optional[torch.Tensor]]] = None,
        run_mask_decoder: bool = True,
    ) -> Dict[str, Any]:
        """统一前向传播：同时输出语言模型 Logits 与（若有像素目标）多尺度掩码 Logits。"""
        embeds, premerge_maps = self._build_multimodal_embeds(images, input_ids)  # [B, L, D_llm]
        lm_logits, pre_norm_hidden = self.llm(embeds, attention_mask)             # [B, L, V], [B, L, D_llm]

        decoder_outputs: List[Optional[Dict[str, torch.Tensor]]] = [None] * images.shape[0]
        if run_mask_decoder and obj_positions is not None and obj_boxes is not None:
            for b in range(images.shape[0]):
                pos_b = obj_positions[b]
                boxes_b = obj_boxes[b]
                if pos_b is None or boxes_b is None or pos_b.numel() == 0:
                    continue
                # 提取当前样本所有 <OBJ> 位置的 pre-norm 隐藏态: [Q_b, D_llm]
                t_seg = pre_norm_hidden[b, pos_b]                                 # [Q_b, D_llm]
                feats_b = [f[b : b + 1] for f in premerge_maps]                   # L × [1, D_v, Hp, Wp]
                decoder_outputs[b] = self.mask_decoder(
                    images[b : b + 1], feats_b, t_seg, boxes_b
                )

        return {
            "lm_logits": lm_logits,                # [B, L, V]
            "pre_norm_hidden": pre_norm_hidden,    # [B, L, D_llm]
            "premerge_maps": premerge_maps,        # L × [B, D_v, Hp, Wp]
            "decoder_outputs": decoder_outputs,    # List[Optional[dict]]
        }

    @torch.no_grad()
    def generate_and_decode(
        self,
        image: torch.Tensor,
        prompt_ids: torch.Tensor,
        tokenizer: Any,
        max_new_tokens: int = 16,
    ) -> Dict[str, Any]:
        """推理闭环：贪心自回归生成结构化坐标+<OBJ>，若出现 <OBJ> 则触发像素解码器。"""
        device = image.device
        seq = prompt_ids.unsqueeze(0).to(device)  # [1, L_prompt]
        img = image.unsqueeze(0)                  # [1, 3, S, S]

        for _ in range(max_new_tokens):
            attn_mask = torch.ones_like(seq)
            out = self.forward(img, seq, attn_mask, run_mask_decoder=False)
            next_token = out["lm_logits"][:, -1, :].argmax(dim=-1, keepdim=True)  # [1, 1]
            seq = torch.cat([seq, next_token], dim=1)
            if int(next_token.item()) == tokenizer.eos_id:
                break

        gen_ids = seq[0].tolist()
        is_none, pred_boxes_np, obj_pos_list = tokenizer.parse_response_boxes(gen_ids)

        mask_outputs = None
        if (not is_none) and len(obj_pos_list) > 0:
            # 用完整生成序列再跑一次前向，取出 <OBJ> 对应的 pre-norm 隐藏态与 ViT 多级特征
            full_out = self.forward(
                img,
                seq,
                torch.ones_like(seq),
                obj_positions=[torch.tensor(obj_pos_list, device=device, dtype=torch.long)],
                obj_boxes=[torch.from_numpy(pred_boxes_np[: len(obj_pos_list)]).to(device)],
                run_mask_decoder=True,
            )
            mask_outputs = full_out["decoder_outputs"][0]

        return {
            "generated_ids": gen_ids,
            "is_none": is_none,
            "pred_boxes": pred_boxes_np,
            "obj_positions": obj_pos_list,
            "mask_outputs": mask_outputs,
        }


if __name__ == "__main__":
    cfg = WeVisOneConfig()
    model = WeVisOneVL(cfg)
    total_params = sum(p.numel() for p in model.parameters())
    dec_params = sum(p.numel() for p in model.mask_decoder.parameters())
    print(f"Toy WeVisOneVL total params: {total_params:,} | pixel decoder: {dec_params:,}")
