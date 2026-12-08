"""Pure-PyTorch streamlined reproduction of Valen-Decision-1.5-2B (Qwen3.5 + Block Attention + MixerHead + GroundingHead).

Official sources:
- Valen heads/grounding/block-attention:
  - checkpoint/Valen-Decision-1.5-2B/modeling_valen.py :: ValenQwenForDecisionMaking
  - checkpoint/Valen-Decision-1.5-2B/runtime_model.py  :: ValenQwen
  - checkpoint/Valen-Decision-1.5-2B/heads.py          :: MixerHead, MixerBlock, RoleHead, role_features
  - checkpoint/Valen-Decision-1.5-2B/grounding.py      :: GroundingHead, BoxFeatures, BoxOutput, decode
  - checkpoint/Valen-Decision-1.5-2B/block_attention.py:: segment_mask, block_mask
- Qwen3.5 backbone:
  - transformers/models/qwen3_5/modeling_qwen3_5.py    :: Qwen3_5Model, Qwen3_5VisionModel, Qwen3_5TextModel,
                                                          Qwen3_5GatedDeltaNet, Qwen3_5Attention, Qwen3_5RMSNorm
  - transformers/vision_utils.py                       :: get_vision_interpolation_indices_and_weights,
                                                          get_vision_position_ids, get_vision_cu_seqlens

Design notes:
- Zero dependency on `transformers`, `flash_attn`, or `fla`. Pure PyTorch only.
- Parameter names match official `model.safetensors` 1:1 (`backbone.visual.*`, `backbone.language_model.*`,
  `head.*`, `grounding.*`), enabling `strict=True` weight loading without renaming.
- Precision contract (matches official `ValenQwenForDecisionMaking._keep_in_fp32_modules_strict`):
  - `backbone` (Qwen3.5 Vision + Language): BF16
  - `head` (MixerHead) & `grounding` (GroundingHead): FP32
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F


# =============================================================================
# 1. Configuration (loaded directly from official config.json)
# =============================================================================

@dataclass
class VisionConfig:
    depth: int = 24
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_heads: int = 16
    in_channels: int = 3
    patch_size: int = 16
    spatial_merge_size: int = 2
    temporal_patch_size: int = 2
    out_hidden_size: int = 2048
    num_position_embeddings: int = 2304
    rope_theta: float = 10000.0


@dataclass
class TextConfig:
    vocab_size: int = 248320
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 24
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    attention_bias: bool = False
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10000000.0
    mrope_section: tuple[int, int, int] = (11, 11, 10)
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 16
    layer_types: tuple[str, ...] = tuple(
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(24)
    )


@dataclass
class ValenConfig:
    vision: VisionConfig
    text: TextConfig
    image_token_id: int = 248056
    video_token_id: int = 248057
    vision_start_token_id: int = 248053
    vision_end_token_id: int = 248054
    full_attention_mask: str = "bbox_blocks"
    head_width: int = 256
    head_layers: int = 2
    head_token_hidden_dim: int = 16
    head_channel_hidden_dim: int = 1024
    grounding_width: int = 512
    grounding_hidden: int = 1024
    max_length: int = 16384

    @classmethod
    def from_json(cls, path: str | Path) -> "ValenConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        vc = raw["vision_config"]
        tc = raw["text_config"]
        rp = tc.get("rope_parameters", {})
        vh = raw.get("valen_head", {})
        vg = raw.get("valen_grounding", {})
        vision = VisionConfig(
            depth=vc["depth"],
            hidden_size=vc["hidden_size"],
            intermediate_size=vc["intermediate_size"],
            num_heads=vc["num_heads"],
            in_channels=vc["in_channels"],
            patch_size=vc["patch_size"],
            spatial_merge_size=vc["spatial_merge_size"],
            temporal_patch_size=vc["temporal_patch_size"],
            out_hidden_size=vc["out_hidden_size"],
            num_position_embeddings=vc["num_position_embeddings"],
            rope_theta=vc.get("rope_parameters", {}).get("rope_theta", 10000.0),
        )
        text = TextConfig(
            vocab_size=tc["vocab_size"],
            hidden_size=tc["hidden_size"],
            intermediate_size=tc["intermediate_size"],
            num_hidden_layers=tc["num_hidden_layers"],
            num_attention_heads=tc["num_attention_heads"],
            num_key_value_heads=tc["num_key_value_heads"],
            head_dim=tc["head_dim"],
            rms_norm_eps=tc["rms_norm_eps"],
            attention_bias=tc.get("attention_bias", False),
            partial_rotary_factor=rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)),
            rope_theta=float(rp.get("rope_theta", 10000000.0)),
            mrope_section=tuple(rp.get("mrope_section", (11, 11, 10))),
            linear_conv_kernel_dim=tc["linear_conv_kernel_dim"],
            linear_key_head_dim=tc["linear_key_head_dim"],
            linear_value_head_dim=tc["linear_value_head_dim"],
            linear_num_key_heads=tc["linear_num_key_heads"],
            linear_num_value_heads=tc["linear_num_value_heads"],
            layer_types=tuple(tc["layer_types"]),
        )
        return cls(
            vision=vision,
            text=text,
            image_token_id=raw["image_token_id"],
            video_token_id=raw["video_token_id"],
            vision_start_token_id=raw["vision_start_token_id"],
            vision_end_token_id=raw["vision_end_token_id"],
            full_attention_mask=raw.get("valen_full_attention_mask", "bbox_blocks"),
            head_width=vh.get("head_width", 256),
            head_layers=vh.get("head_layers", 2),
            head_token_hidden_dim=vh.get("head_token_hidden_dim", 16),
            head_channel_hidden_dim=vh.get("head_channel_hidden_dim", 1024),
            grounding_width=vg.get("width", 512),
            grounding_hidden=vg.get("hidden", 1024),
            max_length=raw.get("valen_max_length", 16384),
        )


# =============================================================================
# 2. Shared Building Blocks: Norms & RoPE
# =============================================================================

class ZeroCenteredRMSNorm(nn.Module):
    """Official: modeling_qwen3_5.py :: Qwen3_5RMSNorm.

    关键工程细节（极易踩坑）：
    Qwen3.5 的 RMSNorm 采用 zero-centered 权重（初始化为 0），计算为 `norm(x) * (1.0 + weight)`，
    且在 FP32 中完成归一化与缩放后再转回输入 dtype，与 Llama 的 `norm(x).to(dtype) * weight` 不同。
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., D]
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)  # [..., D]
        out = normed * (1.0 + self.weight.float())                               # [..., D]
        return out.type_as(x)


class GatedRMSNorm(nn.Module):
    """Official: modeling_qwen3_5.py :: Qwen3_5RMSNormGated.

    注意与 ZeroCenteredRMSNorm 的区别：
    GatedDeltaNet 中的门控 RMSNorm 是标准的 one-centered（权重初始化为 1，直接乘 `self.weight`），
    先在 FP32 算 RMSNorm 并转回 input_dtype 乘 weight，再乘 `silu(gate.float())` 后转回 input_dtype。
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        # x, gate: [N, head_v_dim]
        input_dtype = x.dtype
        x_f = x.float()
        var = x_f.pow(2).mean(-1, keepdim=True)                    # [N, 1]
        normed = x_f * torch.rsqrt(var + self.eps)                 # [N, head_v_dim]
        out = self.weight * normed.to(input_dtype)                 # [N, head_v_dim]
        out = out * F.silu(gate.float())                           # [N, head_v_dim] (promoted to fp32)
        return out.to(input_dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Official: modeling_qwen3_5.py :: rotate_half."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_partial_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Official: modeling_qwen3_5.py :: apply_rotary_pos_emb.

    Qwen3.5-2B 使用 partial_rotary_factor=0.25：head_dim=256 中仅前 64 维做 RoPE，后 192 维直通。
    q: [B, H_q, L, D], k: [B, H_kv, L, D], cos/sin: [B, L, D_rot]
    """
    cos = cos.unsqueeze(1)                                         # [B, 1, L, D_rot]
    sin = sin.unsqueeze(1)                                         # [B, 1, L, D_rot]
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]       # [B, H_q, L, D_rot], [B, H_q, L, D-D_rot]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
    return torch.cat([q_embed, q_pass], dim=-1), torch.cat([k_embed, k_pass], dim=-1)


def apply_vision_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Official: modeling_qwen3_5.py :: apply_rotary_pos_emb_vision.
    q, k: [N, H, D_h]; cos, sin: [N, D_h]
    """
    q_dtype, k_dtype = q.dtype, k.dtype
    cos = cos.unsqueeze(-2).float()                                # [N, 1, D_h]
    sin = sin.unsqueeze(-2).float()                                # [N, 1, D_h]
    q_f, k_f = q.float(), k.float()
    q_out = (q_f * cos) + (rotate_half(q_f) * sin)
    k_out = (k_f * cos) + (rotate_half(k_f) * sin)
    return q_out.to(q_dtype), k_out.to(k_dtype)


# =============================================================================
# 3. Qwen3.5 Vision Encoder
#    Official: modeling_qwen3_5.py :: Qwen3_5VisionModel & vision_utils.py
# =============================================================================

def _vision_bilinear_taps(index: torch.Tensor, size: torch.Tensor, side: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Official: vision_utils.py :: _interpolation_axis_taps_weights (bilinear, align_corners=True)."""
    src = index.float() * (side - 1) / torch.clamp(size - 1, min=1)  # [N]
    floor = torch.floor(src)                                         # [N]
    offsets = torch.arange(0, 2, device=index.device)                # [2]
    taps = (floor.long()[:, None] + offsets).clamp(0, side - 1)      # [N, 2]
    dist = (src[:, None] - floor[:, None] - offsets).abs()           # [N, 2]
    weights = (1.0 - dist).clamp(min=0.0)                            # [N, 2]
    return taps, weights


def vision_pos_embed_interp(
    grid_thw: torch.Tensor, num_grid_per_side: int, spatial_merge_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Official: vision_utils.py :: get_vision_interpolation_indices_and_weights.

    将 48x48 位置编码表双线性插值（align_corners=True）到每张图的 (h, w) 网格，
    并按 2x2 spatial-merge block 顺序展开，与 patchify 后的视觉 token 排列完全一致。
    """
    side = num_grid_per_side
    merge = spatial_merge_size
    device = grid_thw.device
    counts = grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]        # [num_imgs]
    heights = torch.repeat_interleave(grid_thw[:, 1], counts)        # [N]
    widths = torch.repeat_interleave(grid_thw[:, 2], counts)         # [N]
    starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
    within = (torch.arange(int(counts.sum()), device=device) - starts) % (heights * widths)

    # 将 spatial-merge block 顺序还原为 (row, col) 坐标
    blocks_w = widths // merge
    in_col = within % merge
    in_row = (within // merge) % merge
    block_col = (within // (merge * merge)) % blocks_w
    block_row = within // (merge * merge * blocks_w)
    row = block_row * merge + in_row                                 # [N]
    col = block_col * merge + in_col                                 # [N]

    h_taps, h_w = _vision_bilinear_taps(row, heights, side)          # [N, 2]
    w_taps, w_w = _vision_bilinear_taps(col, widths, side)           # [N, 2]
    indices = (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, 4)  # [N, 4]
    weights = (h_w[:, :, None] * w_w[:, None, :]).reshape(-1, 4)               # [N, 4]
    return indices, weights


def vision_position_ids(grid_thw: torch.Tensor, spatial_merge_size: int) -> torch.Tensor:
    """Official: vision_utils.py :: get_vision_position_ids -> [N, 2] (h, w) in merge-block order."""
    device = grid_thw.device
    out = []
    for t, h, w in grid_thw.tolist():
        hpos, wpos = torch.meshgrid(
            torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
        )
        m = spatial_merge_size
        hpos = hpos.reshape(h // m, m, w // m, m).transpose(1, 2).flatten()
        wpos = wpos.reshape(h // m, m, w // m, m).transpose(1, 2).flatten()
        out.append(torch.stack([hpos, wpos], dim=-1).repeat(t, 1))   # [t*h*w, 2]
    return torch.cat(out, dim=0)                                     # [N, 2]


class VisionPatchEmbed(nn.Module):
    """Official: modeling_qwen3_5.py :: Qwen3_5VisionPatchEmbed."""

    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.in_channels = cfg.in_channels
        self.temporal_patch_size = cfg.temporal_patch_size
        self.patch_size = cfg.patch_size
        self.embed_dim = cfg.hidden_size
        k = (cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size)
        self.proj = nn.Conv3d(cfg.in_channels, cfg.hidden_size, kernel_size=k, stride=k, bias=True)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # pixel_values: [N, C * T_p * P * P] -> [N, C, T_p, P, P] -> [N, D_v]
        x = pixel_values.view(-1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size)
        return self.proj(x.to(self.proj.weight.dtype)).view(-1, self.embed_dim)


class VisionAttention(nn.Module):
    """Official: modeling_qwen3_5.py :: Qwen3_5VisionAttention."""

    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.hidden_size // cfg.num_heads
        self.scaling = self.head_dim ** -0.5
        self.qkv = nn.Linear(cfg.hidden_size, cfg.hidden_size * 3, bias=True)
        self.proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        # hidden_states: [N, D_v]
        seq_len = hidden_states.shape[0]
        qkv = self.qkv(hidden_states).reshape(seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(1, 0, 2, 3).unbind(0)                  # each [N, H, D_h]
        cos, sin = position_embeddings
        q, k = apply_vision_rotary_pos_emb(q, k, cos, sin)           # [N, H, D_h]

        # [1, H, N, D_h]
        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)

        # 按帧/图分段执行双向注意力 (is_causal=False)
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        q_splits = torch.split(q, lengths, dim=2)
        k_splits = torch.split(k, lengths, dim=2)
        v_splits = torch.split(v, lengths, dim=2)
        outs = [
            F.scaled_dot_product_attention(qi, ki, vi, is_causal=False, scale=self.scaling)
            for qi, ki, vi in zip(q_splits, k_splits, v_splits)
        ]
        # [1, H, N, D_h] -> [N, D_v]
        out = torch.cat(outs, dim=2).squeeze(0).transpose(0, 1).reshape(seq_len, -1).contiguous()
        return self.proj(out)


class VisionMLP(nn.Module):
    """Official: modeling_qwen3_5.py :: Qwen3_5VisionMLP (gelu_pytorch_tanh)."""

    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.linear_fc1 = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [N, D_v] -> [N, D_mlp] -> [N, D_v]
        return self.linear_fc2(F.gelu(self.linear_fc1(x), approximate="tanh"))


class VisionBlock(nn.Module):
    """Official: modeling_qwen3_5.py :: Qwen3_5VisionBlock."""

    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(cfg.hidden_size, eps=1e-6)
        self.attn = VisionAttention(cfg)
        self.mlp = VisionMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cu_seqlens, position_embeddings)
        x = x + self.mlp(self.norm2(x))
        return x


class VisionPatchMerger(nn.Module):
    """Official: modeling_qwen3_5.py :: Qwen3_5VisionPatchMerger (use_postshuffle_norm=False)."""

    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.hidden_size = cfg.hidden_size * (cfg.spatial_merge_size ** 2)
        self.norm = nn.LayerNorm(cfg.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.linear_fc2 = nn.Linear(self.hidden_size, cfg.out_hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [N, 1024] -> norm -> [N/4, 4096] -> [N/4, 2048]
        x = self.norm(x).view(-1, self.hidden_size)
        return self.linear_fc2(F.gelu(self.linear_fc1(x)))


class Qwen3_5VisionEncoder(nn.Module):
    """Official: modeling_qwen3_5.py :: Qwen3_5VisionModel."""

    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.cfg = cfg
        self.spatial_merge_size = cfg.spatial_merge_size
        self.num_grid_per_side = int(cfg.num_position_embeddings ** 0.5)
        self.patch_embed = VisionPatchEmbed(cfg)
        self.pos_embed = nn.Embedding(cfg.num_position_embeddings, cfg.hidden_size)
        self.blocks = nn.ModuleList([VisionBlock(cfg) for _ in range(cfg.depth)])
        self.merger = VisionPatchMerger(cfg)

        # Axial 2D RoPE inverse frequencies (head_dim // 2 = 32 -> 16 freqs each for H and W)
        head_dim = cfg.hidden_size // cfg.num_heads
        spatial_dim = head_dim // 2
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim))
        self.register_buffer("rotary_inv_freq", inv_freq, persistent=False)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        # pixel_values: [N, 3*2*16*16], grid_thw: [num_imgs, 3]
        device = pixel_values.device
        grid_thw = grid_thw.to(device)
        interp_idx, interp_w = vision_pos_embed_interp(grid_thw, self.num_grid_per_side, self.spatial_merge_size)
        pos_ids = vision_position_ids(grid_thw, self.spatial_merge_size)               # [N, 2]
        seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0])
        cu_seqlens = F.pad(seqlens.cumsum(dim=0, dtype=torch.int32), (1, 0), value=0)  # [num_frames + 1]

        x = self.patch_embed(pixel_values)                                             # [N, 1024]
        pos = (self.pos_embed(interp_idx) * interp_w[:, :, None]).sum(dim=1)           # [N, 1024]
        x = x + pos.to(x.dtype)

        # Axial 2D RoPE: [N, 2, 16] -> flatten -> [N, 32] -> cat -> [N, 64]
        freqs = pos_ids[..., None].float() * self.rotary_inv_freq.to(device)           # [N, 2, 16]
        cos = freqs.cos().flatten(1)
        sin = freqs.sin().flatten(1)
        pos_emb = (torch.cat([cos, cos], dim=-1), torch.cat([sin, sin], dim=-1))       # each [N, 64]

        for blk in self.blocks:
            x = blk(x, cu_seqlens, pos_emb)                                            # [N, 1024]
        return self.merger(x)                                                          # [N / 4, 2048]


# =============================================================================
# 4. Qwen3.5 Hybrid Language Backbone (GatedDeltaNet + Block Full Attention)
#    Official: modeling_qwen3_5.py & block_attention.py
# =============================================================================

PREFIX_SEG, COMMON_SEG, PADDING_SEG = -1, 0, -2


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    """Official: modeling_qwen3_5.py :: l2norm (matches FLA kernel)."""
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Official: modeling_qwen3_5.py :: torch_chunk_gated_delta_rule (prefill, use_qk_l2norm_in_kernel=True).

    纯 PyTorch 分块 Gated Delta Rule 线性注意力（FP32 计算保证数值稳定性）：
      query, key: [B, L, H_k, D_k]
      value:      [B, L, H_v, D_v]
      g:          [B, L, H_v]  (log-space decay <= 0)
      beta:       [B, L, H_v]  (sigmoid update rate in (0, 1))
    返回:
      out:        [B, L, H_v, D_v] (与 query 同 dtype)
    """
    init_dtype = query.dtype
    batch, seq_len, num_k_heads, k_dim = key.shape
    num_v_heads, v_dim = value.shape[-2:]

    if num_k_heads != num_v_heads:
        rep = num_v_heads // num_k_heads
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)

    # [B, H, L, ...] in FP32
    query, key, value, beta, decay = [
        t.transpose(1, 2).to(torch.float32).contiguous() for t in (query, key, value, beta, g)
    ]
    query = _l2norm(query, dim=-1, eps=1e-6) * (k_dim ** -0.5)
    key = _l2norm(key, dim=-1, eps=1e-6)

    pad = (chunk_size - seq_len % chunk_size) % chunk_size
    if pad > 0:
        query, key, value = (F.pad(t, (0, 0, 0, pad)) for t in (query, key, value))
        beta, decay = (F.pad(t, (0, pad)) for t in (beta, decay))

    total_len = seq_len + pad
    num_chunks = total_len // chunk_size

    v_beta = value * beta.unsqueeze(-1)                              # [B, H, L_pad, D_v]
    k_beta = key * beta.unsqueeze(-1)                                # [B, H, L_pad, D_k]

    # 按 chunk_size 切块: [B, H, C, chunk, D]
    query, key, k_beta, v_beta = [
        t.reshape(batch, num_v_heads, num_chunks, chunk_size, t.shape[-1])
        for t in (query, key, k_beta, v_beta)
    ]
    decay = decay.reshape(batch, num_v_heads, num_chunks, chunk_size)  # [B, H, C, chunk]

    strictly_upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
    cum_decay = decay.cumsum(dim=3)                                  # [B, H, C, chunk]
    # pairwise_decay[..., i, j] = exp(cum_decay_i - cum_decay_j) for j <= i, else 0
    pairwise = (cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)).masked_fill(strictly_upper, float("-inf")).exp()

    # UT 变换：将 chunk 内连续的 delta-rule 状态更新压缩为下三角线性方程求解
    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise          # [B, H, C, chunk, chunk]
    intra_attn = (query @ key.transpose(-1, -2)) * pairwise          # [B, H, C, chunk, chunk]
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)          # [B, H, C, chunk, D_k]

    new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)

    state = torch.zeros(batch, num_v_heads, k_dim, v_dim, dtype=torch.float32, device=query.device)
    out = torch.zeros_like(new_values)                               # [B, H, C, chunk, D_v]

    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]          # [B, H, C, 1, 1]

    for i in range(num_chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ state    # [B, H, chunk, D_v]
        inter = query[:, :, i] @ state                               # [B, H, chunk, D_v]
        out[:, :, i] = inter + intra_attn[:, :, i] @ v_new
        state = state * chunk_decay[:, :, i] + key[:, :, i].transpose(-1, -2) @ v_new

    out = out.reshape(batch, num_v_heads, total_len, v_dim)[:, :, :seq_len]
    return out.transpose(1, 2).to(init_dtype).contiguous()           # [B, L, H_v, D_v]


class GatedDeltaNet(nn.Module):
    """Official: modeling_qwen3_5.py :: Qwen3_5GatedDeltaNet.

    线性注意力层（24 层中的 18 层）：在 Valen-Decision-1.5 中始终保持因果。
    """

    def __init__(self, cfg: TextConfig):
        super().__init__()
        self.num_k_heads = cfg.linear_num_key_heads
        self.num_v_heads = cfg.linear_num_value_heads
        self.head_k_dim = cfg.linear_key_head_dim
        self.head_v_dim = cfg.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.in_proj_qkv = nn.Linear(cfg.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(cfg.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(cfg.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(cfg.hidden_size, self.num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=cfg.linear_conv_kernel_dim,
            groups=self.conv_dim,
            padding=cfg.linear_conv_kernel_dim - 1,
            bias=False,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = GatedRMSNorm(self.head_v_dim, eps=cfg.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, cfg.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        # hidden_states: [B, L, D]
        if attention_mask is not None:
            hidden_states = (hidden_states * attention_mask[:, :, None]).to(hidden_states.dtype)

        batch, seq_len, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)  # [B, conv_dim, L]
        z = self.in_proj_z(hidden_states).reshape(batch, seq_len, -1, self.head_v_dim)  # [B, L, H_v, D_v]
        b = self.in_proj_b(hidden_states)                            # [B, L, H_v]
        a = self.in_proj_a(hidden_states)                            # [B, L, H_v]

        # 因果深度可分离 1D 卷积 + SiLU
        mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :seq_len]).transpose(1, 2)      # [B, L, conv_dim]
        q, k, v = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(batch, seq_len, self.num_k_heads, self.head_k_dim)
        k = k.reshape(batch, seq_len, self.num_k_heads, self.head_k_dim)
        v = v.reshape(batch, seq_len, self.num_v_heads, self.head_v_dim)

        beta = b.sigmoid()                                           # [B, L, H_v]
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)  # [B, L, H_v]

        out = chunk_gated_delta_rule(q, k, v, g=g, beta=beta)        # [B, L, H_v, D_v]
        out = self.norm(out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        return self.out_proj(out.reshape(batch, seq_len, self.value_dim))  # [B, L, D]


def build_valen_full_attention_mask(
    mask_mode: str,
    seq_len: int,
    prefix_lengths: torch.Tensor | None,
    segments: torch.Tensor | None,
    attention_mask_2d: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor | None:
    """Official: block_attention.py :: segment_mask & block_mask.

    构造 Valen-Decision-1.5 在 full-attention 层使用的 [B, 1, L, L] 布尔可见性掩码（True=可见）：
    - `causal`: 标准下三角因果掩码（返回 None 交给 SDPA is_causal=True，若无 padding）
    - `block_bidirectional`: 前缀 [0, p) 块内双向且看不到题目区；题目区 [p, L) 块内双向且看到完整前缀
    - `prefix_lm`: 前缀块内双向；题目区因果且看到完整前缀
    - `question_blocks` / `bbox_blocks`: 前缀块内双向；每道题看到前缀 + 公共胶水 token(seg==0) + 同块 token
      （在 `bbox_blocks` 模式下，外部已将所有非 bbox 决策题合并为 seg=1，每道 bbox 题独占独立 seg ID）
    """
    if mask_mode == "causal":
        return None
    assert prefix_lengths is not None, f"{mask_mode} requires valen_prefix_lengths"
    prefix = prefix_lengths.to(device=device, dtype=torch.long).reshape(-1)  # [B]
    batch = prefix.shape[0]
    if attention_mask_2d is None:
        lengths = torch.full((batch,), seq_len, device=device, dtype=torch.long)
    else:
        lengths = attention_mask_2d.to(device).long().sum(-1)

    pos = torch.arange(seq_len, device=device)
    valid_key = pos[None, None, :] < lengths[:, None, None]          # [B, 1, L]
    key_prefix = pos[None, None, :] < prefix[:, None, None]          # [B, 1, L]
    query_prefix = pos[None, :, None] < prefix[:, None, None]        # [B, L, 1]

    if mask_mode in ("question_blocks", "bbox_blocks"):
        assert segments is not None, f"{mask_mode} requires valen_segments"
        seg = segments.to(device)[:, :seq_len]                       # [B, L]
        sq, sk = seg[:, :, None], seg[:, None, :]                    # [B, L, 1], [B, 1, L]
        suffix_rule = key_prefix | (sk == COMMON_SEG) | (sk == sq)   # [B, L, L]
        visible = torch.where(query_prefix, key_prefix, suffix_rule) & valid_key
        # 防止全 False padding 行在 softmax 中出现 NaN
        visible[:, :, 0] |= ~visible.any(dim=-1)
        return visible[:, None]                                      # [B, 1, L, L]

    causal_suffix = mask_mode == "prefix_lm"
    suffix_rule = (pos[None, None, :] <= pos[None, :, None]) if causal_suffix else valid_key
    visible = torch.where(query_prefix, key_prefix, suffix_rule) & valid_key
    return visible[:, None]                                          # [B, 1, L, L]


class Qwen3_5FullAttention(nn.Module):
    """Official: modeling_qwen3_5.py :: Qwen3_5Attention + block_attention.py :: _dense.

    关键改动（相比标准 Qwen2/Llama）：
    1. `q_proj` 输出 2 倍通道，按 head 拆分为 `(query, gate)`，输出乘 `sigmoid(gate)` 后再经 `o_proj`；
    2. 对 `query` 和 `key` 在 `head_dim` 维度做 ZeroCenteredRMSNorm (`q_norm`, `k_norm`)；
    3. 仅在 full-attention 层应用 Valen-1.5 的分块注意力掩码 (`bbox_blocks`)。
    """

    def __init__(self, cfg: TextConfig):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim ** -0.5

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim * 2, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=cfg.attention_bias)
        self.q_norm = ZeroCenteredRMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = ZeroCenteredRMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        full_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # hidden_states: [B, L, D]
        batch, seq_len, _ = hidden_states.shape
        q_and_gate = self.q_proj(hidden_states).view(batch, seq_len, self.num_heads, self.head_dim * 2)
        q, gate = torch.chunk(q_and_gate, 2, dim=-1)                 # each [B, L, H_q, D_h]
        gate = gate.reshape(batch, seq_len, -1)                      # [B, L, H_q * D_h]

        q = self.q_norm(q).transpose(1, 2)                           # [B, H_q, L, D_h]
        k = self.k_norm(self.k_proj(hidden_states).view(batch, seq_len, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        q, k = apply_partial_rotary_pos_emb(q, k, cos, sin)          # [B, H_q/H_kv, L, D_h]

        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)       # [B, H_q, L, D_h]
            v = v.repeat_interleave(self.num_kv_groups, dim=1)       # [B, H_q, L, D_h]

        if full_attn_mask is None:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scaling)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=full_attn_mask, scale=self.scaling)

        attn_out = attn_out.transpose(1, 2).reshape(batch, seq_len, -1).contiguous()  # [B, L, H_q * D_h]
        attn_out = attn_out * torch.sigmoid(gate)                    # Output gate
        return self.o_proj(attn_out)                                 # [B, L, D]


class SwiGLUMLP(nn.Module):
    """Official: modeling_qwen3_5.py :: Qwen3_5MLP."""

    def __init__(self, cfg: TextConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3_5DecoderLayer(nn.Module):
    """Official: modeling_qwen3_5.py :: Qwen3_5DecoderLayer."""

    def __init__(self, cfg: TextConfig, layer_idx: int):
        super().__init__()
        self.block_type = cfg.layer_types[layer_idx]
        if self.block_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(cfg)
        else:
            self.self_attn = Qwen3_5FullAttention(cfg)
        self.mlp = SwiGLUMLP(cfg)
        self.input_layernorm = ZeroCenteredRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = ZeroCenteredRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        linear_attn_mask: torch.Tensor | None,
        full_attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)
        if self.block_type == "linear_attention":
            mixed = self.linear_attn(normed, attention_mask=linear_attn_mask)
        else:
            mixed = self.self_attn(normed, position_embeddings, full_attn_mask=full_attn_mask)
        hidden_states = residual + mixed
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class Qwen3_5TextRotaryEmbedding(nn.Module):
    """Official: modeling_qwen3_5.py :: Qwen3_5TextRotaryEmbedding (Interleaved MRoPE)."""

    def __init__(self, cfg: TextConfig):
        super().__init__()
        rotary_dim = int(cfg.head_dim * cfg.partial_rotary_factor)   # 256 * 0.25 = 64
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)  # [32]
        self.mrope_section = cfg.mrope_section                        # (11, 11, 10)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [3, B, L] -> freqs: [3, B, L, 32]
        freqs = position_ids[..., None].float() * self.inv_freq.to(x.device)
        cos = self._interleave(freqs.cos())                           # [B, L, 64]
        sin = self._interleave(freqs.sin())                           # [B, L, 64]
        return cos.to(x.dtype), sin.to(x.dtype)

    def _interleave(self, freq: torch.Tensor) -> torch.Tensor:
        # Official recomposition_frequencies: T 为底，H 写入 1,4,7,...,31，W 写入 2,5,8,...,29
        out = freq[0].clone()                                         # [B, L, 32]
        for dim, offset in ((1, 1), (2, 2)):
            length = self.mrope_section[dim] * 3
            out[..., offset:length:3] = freq[dim, ..., offset:length:3]
        return torch.cat((out, out), dim=-1)                          # [B, L, 64]


class Qwen3_5TextModel(nn.Module):
    """Official: modeling_qwen3_5.py :: Qwen3_5TextModel."""

    def __init__(self, cfg: TextConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([Qwen3_5DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = ZeroCenteredRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(cfg)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        full_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # inputs_embeds: [B, L, D], position_ids: [3, B, L]
        linear_mask = None
        if attention_mask is not None and not bool(attention_mask.all()):
            linear_mask = attention_mask.to(inputs_embeds.device)
        pos_emb = self.rotary_emb(inputs_embeds, position_ids)
        hidden = inputs_embeds
        for layer in self.layers:
            hidden = layer(hidden, pos_emb, linear_mask, full_attn_mask)
        return self.norm(hidden)                                      # [B, L, D]


class Qwen3_5Backbone(nn.Module):
    """Official: modeling_qwen3_5.py :: Qwen3_5Model (mounted at `self.backbone`)."""

    def __init__(self, cfg: ValenConfig):
        super().__init__()
        self.cfg = cfg
        self.visual = Qwen3_5VisionEncoder(cfg.vision)
        self.language_model = Qwen3_5TextModel(cfg.text)

    def _compute_3d_position_ids(
        self,
        input_ids: torch.Tensor,
        mm_token_type_ids: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Official: modeling_qwen3_5.py :: Qwen3_5Model.get_rope_index -> [3, B, L]."""
        batch, seq_len = input_ids.shape
        device = input_ids.device
        if image_grid_thw is None or mm_token_type_ids is None:
            pos = torch.arange(seq_len, device=device).view(1, 1, -1).expand(3, batch, -1)
            return pos

        merge = self.cfg.vision.spatial_merge_size
        pos_ids = torch.zeros(3, batch, seq_len, dtype=torch.long, device=device)
        grid_iter = iter(image_grid_thw)

        for b in range(batch):
            tok_types = mm_token_type_ids[b]
            valid = attention_mask[b].bool() if attention_mask is not None else None
            if valid is not None:
                tok_types = tok_types[valid]
            current_pos = 0
            chunks = []
            for mod_type, grp in itertools.groupby(enumerate(tok_types.tolist()), lambda x: x[1]):
                grp = list(grp)
                length = grp[-1][0] - grp[0][0] + 1
                if mod_type == 0:  # text
                    chunks.append(torch.arange(length, device=device).view(1, -1).expand(3, -1) + current_pos)
                    current_pos += length
                else:  # image (1)
                    t, h, w = next(grid_iter).tolist()
                    gt, gh, gw = t, h // merge, w // merge
                    pt = torch.arange(gt, device=device) + current_pos
                    ph = torch.arange(gh, device=device) + current_pos
                    pw = torch.arange(gw, device=device) + current_pos
                    tg, hg, wg = torch.meshgrid(pt, ph, pw, indexing="ij")
                    vpos = torch.stack([tg, hg, wg], dim=0).reshape(3, -1)  # [3, gt*gh*gw]
                    chunks.append(vpos)
                    current_pos = int(vpos.max().item()) + 1
            llm_pos = torch.cat(chunks, dim=1)                        # [3, L_valid]
            if valid is not None:
                pos_ids[:, b, valid] = llm_pos
            else:
                pos_ids[:, b] = llm_pos
        return pos_ids

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
        valen_prefix_lengths: torch.Tensor | None = None,
        valen_mask_mode: str = "causal",
        valen_segments: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # input_ids: [B, L]
        inputs_embeds = self.language_model.embed_tokens(input_ids)   # [B, L, 2048]

        if pixel_values is not None and image_grid_thw is not None:
            image_embeds = self.visual(pixel_values, image_grid_thw)  # [N_img_tokens, 2048]
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask = (input_ids == self.cfg.image_token_id).unsqueeze(-1)  # [B, L, 1]
            if int(image_mask.sum().item()) != image_embeds.shape[0]:
                raise ValueError(
                    f"Image token count ({int(image_mask.sum().item())}) != visual features ({image_embeds.shape[0]})"
                )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        position_ids = self._compute_3d_position_ids(input_ids, mm_token_type_ids, image_grid_thw, attention_mask)
        full_mask = build_valen_full_attention_mask(
            mask_mode=valen_mask_mode,
            seq_len=input_ids.shape[1],
            prefix_lengths=valen_prefix_lengths,
            segments=valen_segments,
            attention_mask_2d=attention_mask,
            device=input_ids.device,
        )
        return self.language_model(inputs_embeds, position_ids, attention_mask=attention_mask, full_attn_mask=full_mask)


# =============================================================================
# 5. Valen-Decision-1.5 Heads: MixerHead (Decisions) & GroundingHead (BBox)
#    Official: heads.py & grounding.py
# =============================================================================

class MixerBlock(nn.Module):
    """Official: heads.py :: MixerBlock."""

    def __init__(self, width: int, token_hidden: int, channel_hidden: int):
        super().__init__()
        self.token_norm = nn.LayerNorm(width)
        self.token_mlp = nn.Sequential(nn.Linear(4, token_hidden), nn.GELU(), nn.Linear(token_hidden, 4))
        self.channel_norm = nn.LayerNorm(width)
        self.channel_mlp = nn.Sequential(nn.Linear(width, channel_hidden), nn.GELU(), nn.Linear(channel_hidden, width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [K, 4, W] (K = 候选数, 4 = [context, instruction, candidate, decision] 四个固定角色)
        # Token-mixing 仅在同一候选的 4 个角色之间混合，绝不跨候选行混合
        x = x + self.token_mlp(self.token_norm(x).transpose(1, 2)).transpose(1, 2)
        return x + self.channel_mlp(self.channel_norm(x))


class MixerHead(nn.Module):
    """Official: heads.py :: RoleHead + MixerHead (FP32)."""

    def __init__(
        self,
        hidden_size: int = 2048,
        width: int = 256,
        layers: int = 2,
        token_hidden: int = 16,
        channel_hidden: int = 1024,
    ):
        super().__init__()
        self.input_norm = nn.LayerNorm(hidden_size)
        self.projection = nn.Linear(hidden_size, width)
        self.roles = nn.Parameter(torch.zeros(1, 4, width))
        self.blocks = nn.Sequential(*(MixerBlock(width, token_hidden, channel_hidden) for _ in range(layers)))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    @staticmethod
    def extract_features(
        hidden: torch.Tensor,
        context_span: tuple[int, int],
        instruction_span: tuple[int, int],
        candidate_spans: list[tuple[int, int]],
        decision_position: int,
    ) -> torch.Tensor:
        """Official: heads.py :: role_features -> [K, 4, H] (FP32)."""
        def pool(span: tuple[int, int]) -> torch.Tensor:
            return hidden[0, span[0] : span[1]].float().mean(dim=0)  # [H]

        ctx = pool(context_span)                                      # [H]
        inst = pool(instruction_span)                                 # [H]
        dec = hidden[0, decision_position].float()                    # [H]
        return torch.stack([torch.stack((ctx, inst, pool(sp), dec)) for sp in candidate_spans])  # [K, 4, H]

    def forward(self, role_feats: torch.Tensor) -> torch.Tensor:
        # role_feats: [K, 4, H] -> [K, 4, W] -> MixerBlocks -> read role #2 (candidate) -> [K]
        x = self.projection(self.input_norm(role_feats.float())) + self.roles  # [K, 4, W]
        x = self.blocks(x)                                            # [K, 4, W]
        return self.output(x[:, 2]).squeeze(-1)                       # [K]


@dataclass
class BoxOutput:
    """Official: grounding.py :: BoxOutput + decode."""
    logits: torch.Tensor  # [N_img]
    boxes: torch.Tensor   # [N_img, 4] normalized [x1, y1, x2, y2] in [0, 1]
    grid: tuple[int, int]  # (rows, cols)

    @torch.no_grad()
    def decode(self) -> dict[str, Any]:
        probs = self.logits.float().softmax(dim=-1)                   # [N_img]
        idx = int(probs.argmax().item())
        box = self.boxes[idx].float()                                 # [4]
        cx, cy = cell_centres(self.grid, box.device)
        inside = (cx >= box[0]) & (cx <= box[2]) & (cy >= box[1]) & (cy <= box[3])
        conf = float(probs[inside].sum().item()) if bool(inside.any()) else float(probs[idx].item())
        x1, y1, x2, y2 = (round(float(v), 4) for v in box)
        return {
            "bbox": [x1, y1, x2, y2],
            "point": [round((x1 + x2) / 2.0, 4), round((y1 + y2) / 2.0, 4)],
            "confidence": round(min(max(conf, 0.0), 1.0), 4),
        }


def cell_centres(grid: tuple[int, int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Official: grounding.py :: cell_centres."""
    rows, cols = grid
    y = (torch.arange(rows, device=device, dtype=torch.float32) + 0.5) / rows
    x = (torch.arange(cols, device=device, dtype=torch.float32) + 0.5) / cols
    cy, cx = torch.meshgrid(y, x, indexing="ij")
    return cx.reshape(-1), cy.reshape(-1)


class GroundingHead(nn.Module):
    """Official: grounding.py :: GroundingHead (FP32, FCOS-style visual token grounding)."""

    def __init__(self, hidden_size: int = 2048, width: int = 512, hidden: int = 1024):
        super().__init__()
        self.decision_norm = nn.LayerNorm(hidden_size)
        self.token_norm = nn.LayerNorm(hidden_size)
        self.query = nn.Sequential(nn.Linear(hidden_size, hidden), nn.GELU(), nn.Linear(hidden, width))
        self.key = nn.Linear(hidden_size, width)
        self.gate = nn.Linear(hidden_size, width)
        self.regress = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, 4))
        self.scale = math.sqrt(width)

    def forward(self, decision: torch.Tensor, tokens: torch.Tensor, grid: tuple[int, int]) -> BoxOutput:
        # decision: [H], tokens: [N_img, H], grid: (rows, cols)
        rows, cols = grid
        if tokens.shape[0] != rows * cols:
            raise ValueError(f"Image tokens ({tokens.shape[0]}) != grid ({rows}x{cols})")
        d = self.decision_norm(decision.float())                      # [H]
        t = self.token_norm(tokens.float())                           # [N_img, H]
        q = self.query(d)                                             # [W]
        k = self.key(t)                                               # [N_img, W]
        logits = (k @ q) / self.scale                                 # [N_img]

        # Query-conditioned 边距回归（以格点宽度/高度为单位，+0.5 保证最小框覆盖当前格点）
        distances = F.softplus(self.regress(k * torch.sigmoid(self.gate(d)))) + 0.5  # [N_img, 4]
        cx, cy = cell_centres(grid, logits.device)                    # each [N_img]
        cell = torch.tensor([1.0 / cols, 1.0 / rows, 1.0 / cols, 1.0 / rows], device=logits.device)
        delta = distances * cell                                      # [N_img, 4]
        boxes = torch.stack((cx - delta[:, 0], cy - delta[:, 1], cx + delta[:, 2], cy + delta[:, 3]), dim=-1)
        return BoxOutput(logits=logits, boxes=boxes.clamp(0.0, 1.0), grid=grid)


# =============================================================================
# 6. Top-Level Model: ValenDecisionModel
#    Official: modeling_valen.py :: ValenQwenForDecisionMaking + runtime_model.py
# =============================================================================

class ValenDecisionModel(nn.Module):
    """Streamlined pure-PyTorch Valen-Decision-1.5-2B model (inference-only).

    Module hierarchy matches official `model.safetensors` keys 1:1:
      - `backbone.visual.*`          (BF16)
      - `backbone.language_model.*`  (BF16)
      - `head.*`                     (FP32)
      - `grounding.*`                (FP32)
    """

    def __init__(self, cfg: ValenConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = Qwen3_5Backbone(cfg)
        self.head = MixerHead(
            hidden_size=cfg.text.hidden_size,
            width=cfg.head_width,
            layers=cfg.head_layers,
            token_hidden=cfg.head_token_hidden_dim,
            channel_hidden=cfg.head_channel_hidden_dim,
        )
        self.grounding = GroundingHead(
            hidden_size=cfg.text.hidden_size,
            width=cfg.grounding_width,
            hidden=cfg.grounding_hidden,
        )

    def to_precision_device(self, device: torch.device | str) -> "ValenDecisionModel":
        """Move backbone to BF16 and keep decision/grounding heads in FP32 (official contract)."""
        device = torch.device(device)
        self.backbone.to(device=device, dtype=torch.bfloat16)
        self.head.to(device=device, dtype=torch.float32)
        self.grounding.to(device=device, dtype=torch.float32)
        return self

    @torch.inference_mode()
    def forward_compiled(self, compiled_state: Any) -> list[torch.Tensor | BoxOutput]:
        """Run one shared-state forward pass and score all compiled questions.

        Official: runtime_model.py :: ValenQwen.forward_state + block_attention.py :: forward_kwargs
        """
        if not compiled_state.questions:
            return []
        device = next(self.backbone.parameters()).device
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in compiled_state.inputs.items()}

        first_q = compiled_state.questions[0]
        mask_mode = self.cfg.full_attention_mask
        prefix_lengths = None
        segments = None
        if mask_mode != "causal":
            prefix_lengths = torch.tensor([first_q.context_span[1]], device=device, dtype=torch.long)
            if mask_mode in ("question_blocks", "bbox_blocks"):
                seg = compiled_state.segments
                if mask_mode == "bbox_blocks":
                    # Official: block_attention.py :: forward_kwargs
                    # 定位题（bbox）各自保持独立分块；所有决策题（predicate/choice/score）合并为块 1 共享上下文。
                    bbox_segs = torch.tensor(compiled_state.bbox_segments, dtype=seg.dtype)
                    suffix = seg > COMMON_SEG
                    seg = torch.where(suffix & ~torch.isin(seg, bbox_segs), torch.ones_like(seg), seg)
                segments = seg.unsqueeze(0).to(device)                # [1, L]

        hidden = self.backbone(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            pixel_values=inputs.get("pixel_values"),
            image_grid_thw=inputs.get("image_grid_thw"),
            mm_token_type_ids=inputs.get("mm_token_type_ids"),
            valen_prefix_lengths=prefix_lengths,
            valen_mask_mode=mask_mode,
            valen_segments=segments,
        )                                                             # [1, L, 2048]

        outputs: list[torch.Tensor | BoxOutput] = []
        for q in compiled_state.questions:
            if q.kind == "bbox":
                dec = hidden[0, q.decision_position]                  # [2048]
                img_toks = hidden[0, q.image_positions.to(device)]    # [N_img, 2048]
                outputs.append(self.grounding(dec, img_toks, q.image_grid))
            else:
                role_feats = self.head.extract_features(
                    hidden, q.context_span, q.instruction_span, q.candidate_spans, q.decision_position
                )                                                     # [K, 4, 2048]
                outputs.append(self.head(role_feats))                 # [K]
        return outputs
