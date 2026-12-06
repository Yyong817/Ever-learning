"""
PF-RPN 极简复现 - 核心网络架构 (model.py)
==========================================
严格忠实于官方开源代码 `mmdet/models/detectors/pf_rpn.py` 与 `grounding_dino_head.py`，
剥离 MMDetection/MMCV 复杂框架封装，100% 纯 PyTorch 实现，逐行标清 Tensor Shape 与论文对齐关系。

核心三大创新模块（与官方源码 1:1 对应）：
1. SparseImageAwareAdapter (SIA)：多尺度视觉特征 + AttentionPool2d + 稀疏 MoE Router + ContextDecoder，
   动态生成随图像变化的伪文本嵌入 pseudo_text_embeds [B, 3, D]。
2. CascadeSelfPrompt (CSP)：完全无参数，在多尺度视觉特征上迭代做“余弦相似度阈值掩码平均池化”，
   残差增强核心物体 Token（索引 1）。
3. CenternessGuidedQuerySelection (CG-QS)：基于 Encoder 输出预测 Cls、BBox、Centerness 三分支，
   取一半最高 Centerness + 一半去重后的最高 Cls Score 筛选 Top-K Decoder Queries。

[Simplification] 说明：
- 官方 Backbone 为 Swin-B + ChannelMapper (D=256)，本极简版用 4 层轻量 Conv-FPN + GroupNorm (D=128) 替代。
- 官方 Encoder/Decoder 使用 MMCV 的 CUDA 定制算子 MultiScaleDeformableAttention，本极简版用纯 PyTorch
  标准多头注意力替代，保证在 Windows CPU/GPU 零编译即可秒级运行。
"""

import copy
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ==============================================================================
# 基础数学与位置编码工具
# ==============================================================================
def inverse_sigmoid(x: Tensor, eps: float = 1e-5) -> Tensor:
    """Sigmoid 的反函数 logit(x) = log(x / (1 - x))。

    为什么 DETR / DINO / PF-RPN 要用 inverse_sigmoid？
    - 参考框坐标 ref ∈ (0, 1)，如果直接在 [0, 1] 空间加偏移量 delta，容易越界；
    - 先用 inverse_sigmoid 把 ref 映射回 (-∞, +∞) 实数空间，加上预测偏移 delta，
      再经过 sigmoid 映射回 (0, 1)，既平滑又保证坐标永远合法。
    - clamp(eps, 1-eps) 用于防止 log(0) 导致 -inf / NaN。
    """
    x = x.clamp(min=0.0, max=1.0)
    x1 = x.clamp(min=eps)
    x2 = (1.0 - x).clamp(min=eps)
    return torch.log(x1 / x2)


class SinePositionalEncoding2D(nn.Module):
    """标准 2D 正弦余弦位置编码（与 Grounding DINO / DETR 完全一致）。"""

    def __init__(self, num_feats: int = 64, temperature: float = 20.0) -> None:
        super().__init__()
        self.num_feats = num_feats  # y 方向和 x 方向各占 num_feats，拼起来正好 2 * num_feats = embed_dims
        self.temperature = temperature
        self.scale = 2.0 * math.pi

    def forward(self, feat_map: Tensor) -> Tensor:
        """
        Args:
            feat_map: [B, D, H, W]
        Returns:
            pos:      [B, D, H, W]  (其中 D = 2 * num_feats)
        """
        B, _, H, W = feat_map.shape
        device = feat_map.device
        dtype = feat_map.dtype

        # 构造归一化网格坐标 y_embed, x_embed: [B, H, W] ∈ (0, 2π]
        y_embed = torch.arange(1, H + 1, device=device, dtype=dtype).view(1, H, 1).expand(B, H, W)
        x_embed = torch.arange(1, W + 1, device=device, dtype=dtype).view(1, 1, W).expand(B, H, W)
        y_embed = y_embed / (H + 1e-6) * self.scale
        x_embed = x_embed / (W + 1e-6) * self.scale

        # 频率分母 dim_t: [num_feats]
        dim_t = torch.arange(self.num_feats, device=device, dtype=dtype)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_feats)

        pos_x = x_embed[:, :, :, None] / dim_t  # [B, H, W, num_feats]
        pos_y = y_embed[:, :, :, None] / dim_t  # [B, H, W, num_feats]

        # 偶数位取 sin，奇数位取 cos，再展平回 num_feats
        pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()), dim=-1).flatten(3)
        pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()), dim=-1).flatten(3)

        # 拼接 y 和 x 编码 -> [B, H, W, 2*num_feats] -> [B, D, H, W]
        pos = torch.cat((pos_y, pos_x), dim=-1).permute(0, 3, 1, 2).contiguous()
        return pos


# ==============================================================================
# 轻量多尺度 Backbone + ChannelMapper（模拟 Swin-B + 4层 FPN）
# ==============================================================================
class ConvGNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, num_groups: int = 8) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(num_groups, out_ch), num_channels=out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class MiniMultiLevelBackbone(nn.Module):
    """[Simplification] 替代 Swin-B + ChannelMapper，输出 4 个尺度的视觉特征图。

    输入 [B, 3, 128, 128] -> 输出 4 级特征图（每级通道统一投影到 embed_dims）:
      - Level 0 (stride 8):  [B, D, 16, 16]  (256 tokens，适合小目标)
      - Level 1 (stride 16): [B, D,  8,  8]  ( 64 tokens，适合中目标)
      - Level 2 (stride 32): [B, D,  4,  4]  ( 16 tokens，适合大目标)
      - Level 3 (stride 64): [B, D,  2,  2]  (  4 tokens，全局上下文)
    """

    def __init__(self, embed_dims: int = 128) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            ConvGNReLU(3, 32, stride=2),    # 128 -> 64
            ConvGNReLU(32, 64, stride=2),   # 64  -> 32
        )
        self.stage1 = nn.Sequential(
            ConvGNReLU(64, 96, stride=2),   # 32 -> 16 (Level 0)
            ConvGNReLU(96, 96, stride=1),
        )
        self.stage2 = nn.Sequential(
            ConvGNReLU(96, 128, stride=2),  # 16 -> 8  (Level 1)
            ConvGNReLU(128, 128, stride=1),
        )
        self.stage3 = nn.Sequential(
            ConvGNReLU(128, 192, stride=2), # 8  -> 4  (Level 2)
            ConvGNReLU(192, 192, stride=1),
        )

        # 对应官方 ChannelMapper：把多尺度特征统一对齐到 embed_dims，并额外下采样出第 4 级
        self.channel_mappers = nn.ModuleList([
            nn.Sequential(nn.Conv2d(96, embed_dims, 1), nn.GroupNorm(16, embed_dims)),
            nn.Sequential(nn.Conv2d(128, embed_dims, 1), nn.GroupNorm(16, embed_dims)),
            nn.Sequential(nn.Conv2d(192, embed_dims, 1), nn.GroupNorm(16, embed_dims)),
        ])
        self.extra_level = nn.Sequential(
            nn.Conv2d(192, embed_dims, kernel_size=3, stride=2, padding=1),  # 4 -> 2 (Level 3)
            nn.GroupNorm(16, embed_dims),
        )

    def forward(self, x: Tensor) -> List[Tensor]:
        x = self.stem(x)          # [B,  64, 32, 32]
        c3 = self.stage1(x)       # [B,  96, 16, 16]
        c4 = self.stage2(c3)      # [B, 128,  8,  8]
        c5 = self.stage3(c4)      # [B, 192,  4,  4]

        f0 = self.channel_mappers[0](c3)  # [B, D, 16, 16]
        f1 = self.channel_mappers[1](c4)  # [B, D,  8,  8]
        f2 = self.channel_mappers[2](c5)  # [B, D,  4,  4]
        f3 = self.extra_level(c5)         # [B, D,  2,  2]
        return [f0, f1, f2, f3]


# ==============================================================================
# 官方基础组件：AttentionPool2d、Attention(einsum)、ContextDecoder
# （1:1 提炼自官方 pf_rpn.py L18-186）
# ==============================================================================
class AttentionPool2d(nn.Module):
    """官方 pf_rpn.py L18-72：CLIP 风格的 2D 注意力池化。

    作用：把一个尺度的特征图 [B, D, H, W] 同时编码为：
      1) global_feat [B, D]：聚合整张特征图信息的全局 CLS 向量（给 MoE Router 打分用）；
      2) feature_map [B, D, H, W]：经过全局上下文交互后的局部特征图（给 ContextDecoder 用）。
    """

    def __init__(self, max_spatial_dim: int = 1024, embed_dim: int = 128, num_heads: int = 8) -> None:
        super().__init__()
        # 位置编码：[1 + max_spatial_dim, D]，第 0 位留给全局平均 token
        self.positional_embedding = nn.Parameter(
            torch.randn(max_spatial_dim + 1, embed_dim) / (embed_dim ** 0.5)
        )
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.c_proj = nn.Linear(embed_dim, embed_dim)
        self.num_heads = num_heads
        self.embed_dim = embed_dim

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Args:
            x: [B, D, H, W]
        Returns:
            global_feat: [B, D]
            feature_map: [B, D, H, W]
        """
        B, D, H, W = x.shape
        N = H * W

        # [B, D, H, W] -> [B, D, N] -> [N, B, D] (PyTorch multi_head_attention_forward 默认序列在前)
        x_seq = x.reshape(B, D, N).permute(2, 0, 1)  # [N, B, D]

        # 拼接全局平均池化 token 到第 0 位: [1, B, D] + [N, B, D] -> [1+N, B, D]
        x_seq = torch.cat([x_seq.mean(dim=0, keepdim=True), x_seq], dim=0)

        # 按当前尺度 N 截取对应长度的位置编码并广播相加: [1+N, 1, D]
        pos = self.positional_embedding[: 1 + N, :]  # [1+N, D]
        x_seq = x_seq + pos[:, None, :]              # [1+N, B, D]

        # 与官方完全一致，调用 F.multi_head_attention_forward
        out, _ = F.multi_head_attention_forward(
            query=x_seq,
            key=x_seq,
            value=x_seq,
            embed_dim_to_check=D,
            num_heads=self.num_heads,
            q_proj_weight=self.q_proj.weight,
            k_proj_weight=self.k_proj.weight,
            v_proj_weight=self.v_proj.weight,
            in_proj_weight=None,
            in_proj_bias=torch.cat([self.q_proj.bias, self.k_proj.bias, self.v_proj.bias]),
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0.0,
            out_proj_weight=self.c_proj.weight,
            out_proj_bias=self.c_proj.bias,
            use_separate_proj_weight=True,
            training=self.training,
            need_weights=False,
        )  # out: [1+N, B, D]

        # [1+N, B, D] -> [B, D, 1+N]
        out = out.permute(1, 2, 0).contiguous()
        global_feat = out[:, :, 0]                        # [B, D]
        feature_map = out[:, :, 1:].reshape(B, D, H, W)   # [B, D, H, W]
        return global_feat, feature_map


class EinsumAttention(nn.Module):
    """官方 pf_rpn.py L75-113：使用 torch.einsum 实现的多头注意力（支持自注意力与交叉注意力）。"""

    def __init__(self, dim: int, num_heads: int = 4, proj_drop: float = 0.0) -> None:
        super().__init__()
        assert dim % num_heads == 0, f"dim ({dim}) 必须能被 num_heads ({num_heads}) 整除"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        """
        Args:
            q: [B, N_q, D]
            k: [B, N_k, D]
            v: [B, N_k, D]
        Returns:
            x: [B, N_q, D]
        """
        B, N_q, D = q.shape
        N_k = k.shape[1]

        # 拆成多头: [B, N, D] -> [B, N, H, head_dim]
        # (其中字母对应：b=Batch, n=N_q, m=N_k, k=num_heads, c=head_dim)
        q = self.q_proj(q).reshape(B, N_q, self.num_heads, self.head_dim)  # [B, N_q, H, C]
        k = self.k_proj(k).reshape(B, N_k, self.num_heads, self.head_dim)  # [B, N_k, H, C]
        v = self.v_proj(v).reshape(B, N_k, self.num_heads, self.head_dim)  # [B, N_k, H, C]

        # 使用 einsum 计算缩放点积注意力：沿 c 维度点积求和，输出 [B, H, N_q, N_k]
        # 等价传统写法：torch.matmul(q.transpose(1, 2), k.permute(0, 2, 3, 1)) * self.scale
        attn = torch.einsum("bnkc,bmkc->bknm", q, k) * self.scale          # [B, H, N_q, N_k]
        attn = attn.softmax(dim=-1)                                        # 在 Key 维度归一化

        # 加权求和 Value：沿 m 维度求和 -> [B, N_q, H, C] -> 合并多头 [B, N_q, D]
        # 等价传统写法：torch.matmul(attn, v.transpose(1, 2)).transpose(1, 2).reshape(B, N_q, D)
        x = torch.einsum("bknm,bmkc->bnkc", attn, v).reshape(B, N_q, D)   # [B, N_q, D]
        x = self.proj_drop(self.proj(x))                                   # [B, N_q, D]
        return x


class ContextDecoderLayer(nn.Module):
    """官方 pf_rpn.py L115-138：Pre-Norm Transformer Decoder 层（用于 SIA 的 meta_net）。"""

    def __init__(self, d_model: int, nhead: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attn = EinsumAttention(d_model, nhead, proj_drop=dropout)
        self.cross_attn = EinsumAttention(d_model, nhead, proj_drop=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(self, x: Tensor, mem: Tensor) -> Tensor:
        # x: [B, N_text, D], mem: [B, 1 + H*W, D]
        q = k = v = self.norm1(x)
        x = x + self.self_attn(q, k, v)          # 伪文本 token 之间自注意力
        x = x + self.cross_attn(self.norm2(x), mem, mem)  # 伪文本去查询图像视觉特征
        x = x + self.dropout(self.mlp(self.norm3(x)))
        return x


class ContextDecoder(nn.Module):
    """官方 pf_rpn.py L140-186：SIA 内部共享的轻量视觉-文本上下文解码器 (meta_net)。"""

    def __init__(
        self,
        transformer_width: int = 128,
        transformer_heads: int = 4,
        transformer_layers: int = 2,
        visual_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.memory_proj = nn.Sequential(
            nn.LayerNorm(visual_dim),
            nn.Linear(visual_dim, transformer_width),
            nn.LayerNorm(transformer_width),
        )
        self.text_proj = nn.Sequential(
            nn.LayerNorm(visual_dim),
            nn.Linear(visual_dim, transformer_width),
        )
        self.decoder = nn.ModuleList([
            ContextDecoderLayer(transformer_width, transformer_heads, dropout)
            for _ in range(transformer_layers)
        ])
        self.out_proj = nn.Sequential(
            nn.LayerNorm(transformer_width),
            nn.Linear(transformer_width, visual_dim),
        )
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        # 官方源码工程细节：使用 std=0.02 的截断正态分布初始化，避免 Adapter 初期扰动过大
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0.0)
            nn.init.constant_(module.weight, 1.0)

    def forward(self, text: Tensor, visual: Tensor) -> Tensor:
        # text: [B, 3, D], visual: [B, 1 + H*W, D] -> out: [B, 3, D]
        visual = self.memory_proj(visual)
        x = self.text_proj(text)
        for layer in self.decoder:
            x = layer(x, visual)
        return self.out_proj(x)


# ==============================================================================
# 创新点 1：Sparse Image-Aware Adapter (SIA)
# 对应论文 Section 3.2 & 官方 pf_rpn.py _build_sparse_moe_pseudo_text (L269-321)
# ==============================================================================
class SparseImageAwareAdapter(nn.Module):
    """稀疏图像感知适配器 (SIA)：利用稀疏 MoE 思想，按图像内容自动挑选 Top-K 个最合适的尺度，
    把多尺度视觉信息注入到可学习伪文本嵌入 F^T 中。
    """

    def __init__(
        self,
        embed_dims: int = 128,
        num_pseudo_tokens: int = 3,
        topk: int = 2,
        num_heads: int = 4,
        meta_layers: int = 2,
    ) -> None:
        super().__init__()
        self.num_pseudo_tokens = num_pseudo_tokens
        self.topk = topk

        # 可学习的伪文本初始嵌入 F^T: [1, 3, D]
        # 官方细节：长度 3 对应 Grounding DINO 的 [CLS, object, SEP]，仅索引 1 作为物体正类
        self.learnable_text_embedding = nn.Parameter(torch.randn(1, num_pseudo_tokens, embed_dims))
        nn.init.trunc_normal_(self.learnable_text_embedding, std=0.02)

        # 所有尺度共享的 AttentionPool2d 与 Router、ContextDecoder
        self.vis_proj = AttentionPool2d(max_spatial_dim=1024, embed_dim=embed_dims, num_heads=8)
        self.router = nn.Linear(embed_dims, 1)  # 给每个尺度的全局特征打 1 个标量分
        self.meta_net = ContextDecoder(
            transformer_width=embed_dims,
            transformer_heads=num_heads,
            transformer_layers=meta_layers,
            visual_dim=embed_dims,
            dropout=0.1,
        )

    def forward(
        self, memory: Tensor, spatial_shapes: List[Tuple[int, int]]
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Args:
            memory:         [B, N_vis, D] 展平拼接后的多尺度视觉特征
            spatial_shapes: [(H_0, W_0), ..., (H_{L-1}, W_{L-1})]
        Returns:
            pseudo_text_embeds: [B, 3, D]   融合后的伪文本嵌入
            router_weights:     [B, L, 1]   各尺度的原始路由打分
            idx_selected:       [B, k]      每张图被选中的 Top-K 尺度索引
        """
        B = memory.shape[0]
        multi_level_global_vis_feats: List[Tensor] = []
        expert_feats: List[Tensor] = []

        # Step 1: 逐尺度拆回 2D 特征图，用共享 AttentionPool2d 提取 [全局特征 + 局部序列]
        offset = 0
        for H, W in spatial_shapes:
            num_points = H * W
            vis_feat_l = memory[:, offset : offset + num_points, :]              # [B, H*W, D]
            vis_feat_l = vis_feat_l.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()  # [B, D, H, W]
            vis_global_l, vis_local_l = self.vis_proj(vis_feat_l)                # [B, D], [B, D, H, W]

            multi_level_global_vis_feats.append(vis_global_l)
            # 拼成该尺度的专家特征序列：[B, D, 1] cat [B, D, H*W] -> [B, 1+H*W, D]
            vis_feat = torch.cat(
                [vis_global_l[:, :, None], vis_local_l.flatten(2)], dim=2
            ).permute(0, 2, 1).contiguous()                                      # [B, 1+H*W, D]
            expert_feats.append(vis_feat)
            offset += num_points

        # Step 2: 稀疏 MoE 路由：Router 对 L 个尺度的全局特征打分，选出 Top-K (k=2) 尺度
        expert_global = torch.stack(multi_level_global_vis_feats, dim=1)         # [B, L, D]
        router_weights = self.router(expert_global)                              # [B, L, 1]

        k = min(self.topk, router_weights.size(1))
        idx_selected = torch.topk(router_weights, k=k, dim=1).indices.squeeze(-1)  # [B, k]

        # 只对选中的 Top-K 尺度做 Softmax 归一化权重（稀疏门控核心！）
        gathered_w = router_weights.gather(1, idx_selected.unsqueeze(-1))        # [B, k, 1]
        router_weights_selected = F.softmax(gathered_w, dim=1).squeeze(-1)       # [B, k]

        # Step 3: 仅为被选中的尺度调用 meta_net (ContextDecoder) 交互，节省显存与计算
        text_feat = self.learnable_text_embedding.expand(B, -1, -1)              # [B, 3, D]
        meta_out = torch.zeros(
            B, k, text_feat.size(1), text_feat.size(2),
            device=text_feat.device, dtype=text_feat.dtype
        )                                                                        # [B, k, 3, D]

        for expert_id, exp_feat in enumerate(expert_feats):
            selected = (idx_selected == expert_id)                               # [B, k] bool
            if not selected.any():
                continue
            b_idx, k_idx = selected.nonzero(as_tuple=True)                       # 命中该尺度的样本与槽位
            meta_out[b_idx, k_idx] = self.meta_net(text_feat[b_idx], exp_feat[b_idx])

        # Step 4: 按路由 Softmax 权重加权求和 -> [B, 3, D]
        # router_weights_selected[:, :, None, None]: [B, k, 1, 1] 广播乘以 [B, k, 3, D]
        pseudo_text_embeds = (router_weights_selected[:, :, None, None] * meta_out).sum(dim=1)
        return pseudo_text_embeds, router_weights, idx_selected


# ==============================================================================
# 创新点 2：Cascade Self-Prompt (CSP) —— 100% 无参数！
# 对应论文 Section 3.3 & 官方 pf_rpn.py cascade_self_prompt_enhancement (L247-267)
# ==============================================================================
class CascadeSelfPrompt(nn.Module):
    """级联自提示模块 (CSP)：无任何可训练参数。

    核心思想：
    - 用当前物体伪文本嵌入与各尺度视觉特征算余弦相似度；
    - 保留相似度 > thr 的高响应前景区域（Masked Average Pooling），残差加回物体嵌入；
    - 迭代 iter_num=3 次、每次级联扫过所有尺度，逐步把遗漏的小目标/边缘目标拉进语义表示。
    """

    def __init__(self, sp_thr: float = 0.3, sp_iter_num: int = 3) -> None:
        super().__init__()
        self.sp_thr = sp_thr          # 官方配置 pf-rpn_coco-imagenet.py: sp_thr=0.3
        self.sp_iter_num = sp_iter_num  # 官方配置: sp_iter_num=3

    def forward(
        self,
        vis_embedding: Tensor,
        pseudo_text_embeds: Tensor,
        spatial_shapes: List[Tuple[int, int]],
    ) -> Tuple[Tensor, Tensor]:
        """
        Args:
            vis_embedding:      [B, N_vis, D]
            pseudo_text_embeds: [B, 3, D]
            spatial_shapes:     [(H_0, W_0), ...]
        Returns:
            text_embeddings:    [B, 3, D] 增强后的伪文本（仅索引 1 被更新）
            vis_sim_map_l0:     [B, H_0, W_0] 第 0 尺度（最高分辨率）的余弦相似度图，供可视化用
        """
        B = vis_embedding.shape[0]
        # 官方 pf_rpn.py L350：只取出中间的 "object" token [B, 1, D] 进行级联增强
        obj_token = pseudo_text_embeds[:, 1:2, :]  # [B, 1, D]
        vis_sim_map_l0 = None

        for it in range(self.sp_iter_num):
            offset = 0
            for lvl, (H, W) in enumerate(spatial_shapes):
                vis_feat_map = vis_embedding[:, offset : offset + H * W, :]      # [B, H*W, D]
                offset += H * W

                # 计算逐像素与物体 Token 的余弦相似度: [B, H*W, D] @ [B, D, 1] -> [B, H*W, 1]
                cos_sim = F.normalize(vis_feat_map, dim=-1) @ F.normalize(
                    obj_token, dim=-1
                ).permute(0, 2, 1).contiguous()

                if it == self.sp_iter_num - 1 and lvl == 0:
                    vis_sim_map_l0 = cos_sim.detach().reshape(B, H, W)           # [B, H_0, W_0]

                # 阈值二值掩码（官方细节：先 clamp(0, 1) 再与 thr 比较）
                mask_f = (cos_sim.clamp(0.0, 1.0) > self.sp_thr).float()         # [B, H*W, 1]

                # Masked Average Pooling（官方防 NaN 关键细节：分母必须 clamp(min=1e-6)！）
                masked_vis_feat_sum = (vis_feat_map * mask_f).sum(dim=1, keepdim=True)  # [B, 1, D]
                masked_count = mask_f.sum(dim=1, keepdim=True).clamp(min=1e-6)          # [B, 1, 1]
                map_vis_feat = masked_vis_feat_sum / masked_count                       # [B, 1, D]

                # 残差更新物体 Token
                obj_token = obj_token + map_vis_feat                             # [B, 1, D]

        # 官方 pf_rpn.py L354-355 关键避坑点：
        # 必须先 .clone() 再切片写回，否则原地修改会破坏 autograd 所需的中间梯度缓存！
        text_embeddings = pseudo_text_embeds.clone()
        text_embeddings[:, 1:2, :] = obj_token                                   # [B, 3, D]
        return text_embeddings, vis_sim_map_l0


# ==============================================================================
# 轻量视觉-文本双向融合 Encoder（模拟 Grounding DINO Feature Enhancer）
# ==============================================================================
class BiDirectionalFusionEncoderLayer(nn.Module):
    """[Simplification] 纯 PyTorch 版视觉-文本融合编码层：
    视觉自注意力 + 视觉<->文本双向交叉注意力 + 各自 FFN。
    """

    def __init__(self, embed_dims: int = 128, num_heads: int = 4, ffn_dim: int = 256) -> None:
        super().__init__()
        # 视觉-文本双向融合
        self.v2l_attn = EinsumAttention(embed_dims, num_heads)
        self.l2v_attn = EinsumAttention(embed_dims, num_heads)
        self.v_gamma = nn.Parameter(torch.full((embed_dims,), 1e-2))  # 类似官方 BiMultiHeadAttention 的 gamma 缩放
        self.l_gamma = nn.Parameter(torch.full((embed_dims,), 1e-2))
        self.norm_v_fuse = nn.LayerNorm(embed_dims)
        self.norm_l_fuse = nn.LayerNorm(embed_dims)

        # 视觉自注意力 + FFN
        self.vis_self_attn = EinsumAttention(embed_dims, num_heads)
        self.norm_v1 = nn.LayerNorm(embed_dims)
        self.norm_v2 = nn.LayerNorm(embed_dims)
        self.vis_ffn = nn.Sequential(
            nn.Linear(embed_dims, ffn_dim), nn.ReLU(inplace=True), nn.Linear(ffn_dim, embed_dims)
        )

        # 文本自注意力 + FFN
        self.text_self_attn = EinsumAttention(embed_dims, num_heads)
        self.norm_l1 = nn.LayerNorm(embed_dims)
        self.norm_l2 = nn.LayerNorm(embed_dims)
        self.text_ffn = nn.Sequential(
            nn.Linear(embed_dims, ffn_dim), nn.ReLU(inplace=True), nn.Linear(ffn_dim, embed_dims)
        )

    def forward(
        self, vis: Tensor, vis_pos: Tensor, text: Tensor
    ) -> Tuple[Tensor, Tensor]:
        # vis: [B, N_vis, D], vis_pos: [B, N_vis, D], text: [B, 3, D]
        # 1. 视觉 <-> 文本双向交互（残差乘以小初值 gamma，保持预训练特征稳定）
        v_norm, l_norm = self.norm_v_fuse(vis), self.norm_l_fuse(text)
        vis = vis + self.v_gamma * self.v2l_attn(v_norm, l_norm, l_norm)  # 视觉吸收伪文本语义
        text = text + self.l_gamma * self.l2v_attn(l_norm, v_norm, v_norm)  # 伪文本吸收视觉信息

        # 2. 视觉自注意力（仅在 Q/K 上加 2D 位置编码，V 不加，标准 DETR 写法）
        q_v = k_v = vis + vis_pos
        vis = self.norm_v1(vis + self.vis_self_attn(q_v, k_v, vis))
        vis = self.norm_v2(vis + self.vis_ffn(vis))

        # 3. 伪文本自注意力
        text = self.norm_l1(text + self.text_self_attn(text, text, text))
        text = self.norm_l2(text + self.text_ffn(text))
        return vis, text


# ==============================================================================
# 对比分类头 ContrastiveEmbed（1:1 对应官方 grounding_dino_head.py L48-114）
# ==============================================================================
class ContrastiveEmbed(nn.Module):
    """视觉特征与伪文本特征的逐 Token 点积相似度分类头。"""

    def __init__(self, log_scale: float = 0.0) -> None:
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor([float(log_scale)]))  # 对应官方 learnable exp(log_scale)

    def forward(self, visual_feat: Tensor, text_feat: Tensor) -> Tensor:
        """
        Args:
            visual_feat: [B, Q, D]
            text_feat:   [B, 3, D]
        Returns:
            logits:      [B, Q, 3] 每个 query 与 3 个伪文本 token 的对比 logits
        """
        # [B, Q, D] @ [B, D, 3] -> [B, Q, 3]
        logits = visual_feat @ text_feat.transpose(-1, -2)
        logits = logits * self.log_scale.exp()
        return logits


# ==============================================================================
# 创新点 3：Centerness-Guided Query Selection (CG-QS)
# 对应论文 Section 3.4 & 官方 pf_rpn.py L392-461
# ==============================================================================
class CenternessGuidedQuerySelection(nn.Module):
    """中心度引导的查询选择模块 (CG-QS)：
    1. 在 Encoder 输出网格上生成初始先验框 proposals；
    2. 分别预测对比分类分 cls_score、初始框回归 coord、中心度得分 conf_score；
    3. 选前 Q//2 个 Centerness 最高的点 + 去重后选 Q - Q//2 个 Cls Score 最高的点！
    """

    def __init__(self, embed_dims: int = 128, num_queries: int = 32) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.memory_trans_fc = nn.Linear(embed_dims, embed_dims)
        self.memory_trans_norm = nn.LayerNorm(embed_dims)

    @staticmethod
    def gen_encoder_output_proposals(
        memory: Tensor, spatial_shapes: List[Tuple[int, int]]
    ) -> Tuple[Tensor, Tensor]:
        """按 Deformable-DETR / DINO 规则，在每个尺度的每个网格点生成初始 (cx, cy, w, h) 先验框。"""
        B, N_vis, D = memory.shape
        device, dtype = memory.device, memory.dtype
        proposals = []

        for lvl, (H, W) in enumerate(spatial_shapes):
            # 生成网格中心坐标 ∈ (0, 1): [H, W]
            grid_y, grid_x = torch.meshgrid(
                torch.linspace(0, H - 1, H, device=device, dtype=dtype),
                torch.linspace(0, W - 1, W, device=device, dtype=dtype),
                indexing="ij",
            )
            cx = (grid_x + 0.5) / W  # [H, W]
            cy = (grid_y + 0.5) / H  # [H, W]
            # 越深层的特征图感受野越大，先验宽高按 0.05 * 2^lvl 递增（官方 DINO 标准公式）
            wh = torch.full_like(cx, 0.05 * (2.0 ** lvl))
            proposal = torch.stack([cx, cy, wh, wh], dim=-1).reshape(1, H * W, 4).expand(B, -1, -1)
            proposals.append(proposal)

        output_proposals = torch.cat(proposals, dim=1)                 # [B, N_vis, 4]
        output_proposals_unact = inverse_sigmoid(output_proposals)     # 转换到实数 logit 空间，方便加偏移量
        return memory, output_proposals_unact

    def select_score_guided_queries(self, conf_score: Tensor, cls_score: Tensor) -> Tensor:
        """官方 pf_rpn.py L392-421 `_select_score_guided_queries` 1:1 复现。

        Args:
            conf_score: [B, N_vis] 中心度预测分 ∈ (0, 1)
            cls_score:  [B, N_vis] 对比分类最高分 ∈ (0, 1)
        Returns:
            topk_indices: [B, Q]   选中的 encoder token 索引
        """
        B, N_vis = conf_score.shape
        Q = min(self.num_queries, N_vis)
        conf_num = Q // 2
        cls_num = Q - conf_num

        # 1. 先按 Centerness 选前 Q//2 个高定位中心度查询
        conf_topk = torch.topk(conf_score, k=conf_num, dim=1).indices  # [B, Q//2]
        # 2. 按 Cls Score 预取前 Q 个候选查询，用于去重补齐
        cls_topk = torch.topk(cls_score, k=Q, dim=1).indices           # [B, Q]

        cls_remaining_list: List[Tensor] = []
        for b_idx in range(B):
            conf_idx = conf_topk[b_idx]  # [conf_num]
            cls_idx = cls_topk[b_idx]    # [Q]

            # 广播比较去重：[Q, 1] == [1, conf_num] -> [Q, conf_num] -> any(dim=1) -> [Q]
            dup_mask = (cls_idx.unsqueeze(1) == conf_idx.unsqueeze(0)).any(dim=1)
            remaining = cls_idx[~dup_mask]

            if remaining.numel() < cls_num:
                # 极端边界兜底（几乎只在 N_vis 极小时触发）
                if remaining.numel() == 0:
                    remaining = cls_idx[:1].repeat(cls_num)
                else:
                    pad_num = cls_num - remaining.numel()
                    remaining = torch.cat([remaining, remaining[-1:].repeat(pad_num)], dim=0)
            else:
                remaining = remaining[:cls_num]
            cls_remaining_list.append(remaining.unsqueeze(0))

        cls_remaining = torch.cat(cls_remaining_list, dim=0)           # [B, cls_num]
        topk_indices = torch.cat([conf_topk, cls_remaining], dim=1)    # [B, Q]
        return topk_indices

    def forward(
        self,
        memory: Tensor,
        memory_text: Tensor,
        spatial_shapes: List[Tuple[int, int]],
        enc_cls_branch: nn.Module,
        enc_reg_branch: nn.Module,
        enc_conf_branch: nn.Module,
    ) -> Dict[str, Tensor]:
        """执行 CG-QS，返回选中的 Top-K Encoder 预测（用于辅助监督）及 Decoder 初始参考框。"""
        # 1. 生成先验框并做内存投影
        output_memory, output_proposals_unact = self.gen_encoder_output_proposals(memory, spatial_shapes)
        output_memory = self.memory_trans_norm(self.memory_trans_fc(output_memory))  # [B, N_vis, D]

        # 2. 三分支预测（对比分类、边框偏移、中心度）
        enc_cls_logits = enc_cls_branch(output_memory, memory_text)                  # [B, N_vis, 3]
        enc_coord_unact = enc_reg_branch(output_memory) + output_proposals_unact     # [B, N_vis, 4]
        enc_conf_scores = enc_conf_branch(output_memory).squeeze(-1).sigmoid()       # [B, N_vis]
        cls_score = enc_cls_logits.max(dim=-1)[0].sigmoid()                          # [B, N_vis]

        # 3. 中心度 + 分类分联合去重筛选 Top-K
        topk_indices = self.select_score_guided_queries(enc_conf_scores, cls_score)  # [B, Q]

        num_tokens = enc_cls_logits.shape[-1]
        topk_cls_logits = torch.gather(
            enc_cls_logits, 1, topk_indices.unsqueeze(-1).expand(-1, -1, num_tokens)
        )                                                                            # [B, Q, 3]
        topk_coords_unact = torch.gather(
            enc_coord_unact, 1, topk_indices.unsqueeze(-1).expand(-1, -1, 4)
        )                                                                            # [B, Q, 4]
        topk_coords = topk_coords_unact.sigmoid()                                    # [B, Q, 4]
        topk_conf_scores = torch.gather(
            enc_conf_scores.unsqueeze(-1), 1, topk_indices.unsqueeze(-1)
        )                                                                            # [B, Q, 1]

        # 官方 pf_rpn.py L458 关键细节：传给 Decoder 的参考框必须 .detach()，阻断梯度互相干扰！
        init_reference_points = topk_coords_unact.detach().sigmoid()                 # [B, Q, 4]

        return {
            "enc_cls_logits": topk_cls_logits,             # [B, Q, 3]
            "enc_bbox_preds": topk_coords,                 # [B, Q, 4]
            "enc_conf_preds": topk_conf_scores,            # [B, Q, 1]
            "init_reference_points": init_reference_points,# [B, Q, 4]
            "topk_indices": topk_indices,                  # [B, Q]
        }


# ==============================================================================
# 轻量 Transformer Decoder（含参考框位置编码 + 逐层迭代精修）
# ==============================================================================
class PFRPNDecoderLayer(nn.Module):
    """[Simplification] 标准 Grounding DINO Decoder 层：
    Query 自注意力 -> 文本交叉注意力 -> 视觉交叉注意力 -> FFN。
    """

    def __init__(self, embed_dims: int = 128, num_heads: int = 4, ffn_dim: int = 256) -> None:
        super().__init__()
        self.self_attn = EinsumAttention(embed_dims, num_heads)
        self.cross_attn_text = EinsumAttention(embed_dims, num_heads)
        self.cross_attn_vis = EinsumAttention(embed_dims, num_heads)
        self.norm1 = nn.LayerNorm(embed_dims)
        self.norm2 = nn.LayerNorm(embed_dims)
        self.norm3 = nn.LayerNorm(embed_dims)
        self.norm4 = nn.LayerNorm(embed_dims)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, ffn_dim), nn.ReLU(inplace=True), nn.Linear(ffn_dim, embed_dims)
        )

    def forward(
        self, query: Tensor, query_pos: Tensor, memory: Tensor, memory_pos: Tensor, memory_text: Tensor
    ) -> Tensor:
        # 1. Query 自注意力（抑制重复框）
        q = k = query + query_pos
        query = self.norm1(query + self.self_attn(q, k, query))
        # 2. Query -> Pseudo-Text 交叉注意力（注入 "object" 语义）
        query = self.norm2(query + self.cross_attn_text(query + query_pos, memory_text, memory_text))
        # 3. Query -> Visual Memory 交叉注意力（聚合目标外观与边界信息）
        query = self.norm3(query + self.cross_attn_vis(query + query_pos, memory + memory_pos, memory))
        # 4. FFN
        query = self.norm4(query + self.ffn(query))
        return query


# ==============================================================================
# 完整 PF-RPN 模型（整合 Backbone + SIA + CSP + Encoder + CG-QS + Decoder + Head）
# ==============================================================================
class PFRPN(nn.Module):
    """PF-RPN: Prompt-Free Universal Region Proposal Network (极简完整可运行版)。"""

    def __init__(
        self,
        embed_dims: int = 128,
        num_queries: int = 32,
        num_feature_levels: int = 4,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,
        num_pseudo_tokens: int = 3,
        topk: int = 2,
        sp_thr: float = 0.3,
        sp_iter_num: int = 3,
    ) -> None:
        super().__init__()
        self.embed_dims = embed_dims
        self.num_queries = num_queries
        self.num_feature_levels = num_feature_levels
        self.num_decoder_layers = num_decoder_layers

        # 1. 多尺度视觉特征提取器 + 位置编码 + 尺度嵌入
        self.backbone = MiniMultiLevelBackbone(embed_dims=embed_dims)
        self.pos_encoding = SinePositionalEncoding2D(num_feats=embed_dims // 2)
        self.level_embed = nn.Parameter(torch.randn(num_feature_levels, embed_dims) * 0.02)

        # 2. 创新点 1：Sparse Image-Aware Adapter (SIA)
        self.sia = SparseImageAwareAdapter(
            embed_dims=embed_dims,
            num_pseudo_tokens=num_pseudo_tokens,
            topk=topk,
            num_heads=4,
            meta_layers=2,
        )

        # 3. 创新点 2：Cascade Self-Prompt (CSP，完全无参数)
        self.csp = CascadeSelfPrompt(sp_thr=sp_thr, sp_iter_num=sp_iter_num)

        # 4. 视觉-文本双向融合编码器
        self.encoder = nn.ModuleList([
            BiDirectionalFusionEncoderLayer(embed_dims=embed_dims, num_heads=4, ffn_dim=embed_dims * 2)
            for _ in range(num_encoder_layers)
        ])

        # 5. 创新点 3：Centerness-Guided Query Selection (CG-QS)
        self.cg_qs = CenternessGuidedQuerySelection(embed_dims=embed_dims, num_queries=num_queries)

        # 6. Transformer Decoder 与参考框位置编码投影
        self.query_embedding = nn.Embedding(num_queries, embed_dims)
        self.ref_point_head = nn.Sequential(
            nn.Linear(4, embed_dims), nn.ReLU(inplace=True), nn.Linear(embed_dims, embed_dims)
        )
        self.decoder = nn.ModuleList([
            PFRPNDecoderLayer(embed_dims=embed_dims, num_heads=4, ffn_dim=embed_dims * 2)
            for _ in range(num_decoder_layers)
        ])

        # 7. 检测头分支（共 num_decoder_layers + 1 份：前 N_dec 份给 Decoder 各层，最后 1 份给 Encoder CG-QS）
        num_pred = num_decoder_layers + 1
        self.cls_branches = nn.ModuleList([ContrastiveEmbed(log_scale=0.0) for _ in range(num_pred)])
        self.reg_branches = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dims, embed_dims),
                nn.ReLU(inplace=True),
                nn.Linear(embed_dims, embed_dims),
                nn.ReLU(inplace=True),
                nn.Linear(embed_dims, 4),
            )
            for _ in range(num_pred)
        ])
        # 官方 grounding_dino_head.py L160-169：新增轻量 Centerness 分支（2 层 MLP）
        self.conf_branches = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dims, embed_dims),
                nn.ReLU(inplace=True),
                nn.Linear(embed_dims, 1),
            )
            for _ in range(num_pred)
        ])
        self._init_head_weights()

    def _init_head_weights(self) -> None:
        # 官方 grounding_dino_head.py L170-185：回归头与中心度头末层零初始化，保证初期输出稳定在参考框附近
        for m in self.reg_branches:
            nn.init.constant_(m[-1].weight, 0.0)
            nn.init.constant_(m[-1].bias, 0.0)
        for m in self.conf_branches:
            nn.init.constant_(m[-1].weight, 0.0)
            nn.init.constant_(m[-1].bias, 0.0)

    def _flatten_multi_level_feats(
        self, img_feats: List[Tensor]
    ) -> Tuple[Tensor, Tensor, List[Tuple[int, int]]]:
        """将 4 个尺度的 2D 特征图展平拼接成序列 [B, N_vis, D]，同时构造对应的 2D 位置编码 + 尺度编码。"""
        feat_flatten, pos_flatten, spatial_shapes = [], [], []
        for lvl, feat in enumerate(img_feats):
            B, D, H, W = feat.shape
            spatial_shapes.append((H, W))
            pos = self.pos_encoding(feat)                                     # [B, D, H, W]

            feat_seq = feat.flatten(2).transpose(1, 2)                        # [B, H*W, D]
            pos_seq = pos.flatten(2).transpose(1, 2) + self.level_embed[lvl].view(1, 1, D)  # [B, H*W, D]
            feat_flatten.append(feat_seq)
            pos_flatten.append(pos_seq)

        memory = torch.cat(feat_flatten, dim=1)                               # [B, N_vis, D]
        memory_pos = torch.cat(pos_flatten, dim=1)                            # [B, N_vis, D]
        return memory, memory_pos, spatial_shapes

    def forward(self, images: Tensor) -> Dict[str, Tensor]:
        """
        Args:
            images: [B, 3, H, W]
        Returns:
            outputs: 包含所有 Decoder 层预测、Encoder 两阶段预测、Router 权重和 CSP 激活图的字典
        """
        B = images.shape[0]

        # 1. 多尺度特征提取并展平
        img_feats = self.backbone(images)                                     # List[[B, D, H_l, W_l]]
        memory, memory_pos, spatial_shapes = self._flatten_multi_level_feats(img_feats)  # [B, N_vis, D]

        # 2. 创新点 1 (SIA)：基于稀疏 MoE 构造随图像自适应的伪文本嵌入
        pseudo_text_embeds, router_weights, router_topk_idx = self.sia(memory, spatial_shapes)  # [B, 3, D]

        # 3. 创新点 2 (CSP)：无参数级联自提示，增强 "object" token (索引 1)
        text_embeddings, csp_sim_map = self.csp(memory, pseudo_text_embeds, spatial_shapes)     # [B, 3, D]

        # 4. 视觉-文本双向融合 Encoder
        memory_text = text_embeddings
        for enc_layer in self.encoder:
            memory, memory_text = enc_layer(memory, memory_pos, memory_text)  # [B, N_vis, D], [B, 3, D]

        # 5. 创新点 3 (CG-QS)：用 Encoder 专属头预测三分支并按 Centerness+Cls 筛选 Top-K Queries
        enc_idx = self.num_decoder_layers
        qs_out = self.cg_qs(
            memory=memory,
            memory_text=memory_text,
            spatial_shapes=spatial_shapes,
            enc_cls_branch=self.cls_branches[enc_idx],
            enc_reg_branch=self.reg_branches[enc_idx],
            enc_conf_branch=self.conf_branches[enc_idx],
        )

        # 6. Transformer Decoder 逐层解码 + 迭代框精修 (Iterative Box Refinement)
        query = self.query_embedding.weight.unsqueeze(0).expand(B, -1, -1)    # [B, Q, D]
        reference_points = qs_out["init_reference_points"]                    # [B, Q, 4]

        all_cls_logits, all_bbox_preds, all_conf_preds = [], [], []
        for lid, dec_layer in enumerate(self.decoder):
            query_pos = self.ref_point_head(reference_points)                 # [B, Q, D]
            query = dec_layer(query, query_pos, memory, memory_pos, memory_text)  # [B, Q, D]

            # 本层三分支预测
            cls_logits = self.cls_branches[lid](query, memory_text)           # [B, Q, 3]
            delta_bbox = self.reg_branches[lid](query)                        # [B, Q, 4]
            # 迭代精修：在 logit 空间累加偏移量再映射回 (0, 1)
            new_bbox = (inverse_sigmoid(reference_points) + delta_bbox).sigmoid()  # [B, Q, 4]
            conf_pred = self.conf_branches[lid](query).sigmoid()              # [B, Q, 1]

            all_cls_logits.append(cls_logits)
            all_bbox_preds.append(new_bbox)
            all_conf_preds.append(conf_pred)

            # DINO 迭代精修习惯：将新框 .detach() 后作为下一层的参考框，防止梯度链爆炸
            reference_points = new_bbox.detach()

        return {
            "all_cls_logits": torch.stack(all_cls_logits, dim=0),   # [N_dec, B, Q, 3]
            "all_bbox_preds": torch.stack(all_bbox_preds, dim=0),   # [N_dec, B, Q, 4]
            "all_conf_preds": torch.stack(all_conf_preds, dim=0),   # [N_dec, B, Q, 1]
            "enc_cls_logits": qs_out["enc_cls_logits"],             # [B, Q, 3]
            "enc_bbox_preds": qs_out["enc_bbox_preds"],             # [B, Q, 4]
            "enc_conf_preds": qs_out["enc_conf_preds"],             # [B, Q, 1]
            "router_weights": router_weights,                       # [B, L, 1]
            "router_topk_idx": router_topk_idx,                     # [B, k]
            "csp_sim_map": csp_sim_map,                             # [B, H_0, W_0]
        }

    @torch.no_grad()
    def predict(self, images: Tensor, score_mode: str = "both") -> List[Dict[str, Tensor]]:
        """推理后处理（对应官方 grounding_dino_head.py L486-501）。

        注：官方源码 forward() 已对 conf_pred 做过一次 sigmoid，_predict_by_feat_single() L490 又做了一次 sigmoid；
        这里保持数学一致（仅单次 sigmoid），支持 'both'(相加) / 'cls' / 'fuse'(几何加权) 三种融合方式。
        """
        self.eval()
        out = self.forward(images)
        cls_logits = out["all_cls_logits"][-1]   # [B, Q, 3] 取最后一层 Decoder 输出
        bbox_preds = out["all_bbox_preds"][-1]   # [B, Q, 4]
        conf_preds = out["all_conf_preds"][-1].squeeze(-1)  # [B, Q] ∈ (0, 1)

        cls_scores = cls_logits.sigmoid().max(dim=-1)[0]    # [B, Q] ∈ (0, 1)

        if score_mode == "both":
            joint_scores = 0.5 * (cls_scores + conf_preds)  # 归一化到 [0, 1] 方便直观展示（等价排序于 conf + cls）
        elif score_mode == "cls":
            joint_scores = cls_scores
        elif score_mode == "fuse":
            joint_scores = (cls_scores ** 0.4) * (conf_preds ** 0.6)
        else:
            raise ValueError(f"Unsupported score_mode: {score_mode}")

        results = []
        for b in range(images.shape[0]):
            order = torch.argsort(joint_scores[b], descending=True)
            results.append({
                "boxes": bbox_preds[b][order],          # [Q, 4] 归一化 cxcywh
                "scores": joint_scores[b][order],       # [Q]
                "cls_scores": cls_scores[b][order],     # [Q]
                "conf_scores": conf_preds[b][order],    # [Q]
                "csp_sim_map": out["csp_sim_map"][b],   # [H_0, W_0]
                "router_weights": out["router_weights"][b].squeeze(-1),  # [L]
            })
        return results
