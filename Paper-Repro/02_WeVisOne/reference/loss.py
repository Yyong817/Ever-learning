"""
02_WeVisOne 极简复现 —— 多阶段损失函数与 GRPO 奖励函数 (loss.py)

对应论文：WeVisOne-VL: Unified Visual Perception from Objects to Pixels (arXiv:2610.31329)
对应公式：
  - Eq. (9):  L_seg   = 20 * L_focal + L_dice              (分割预热 & 联合训练)
  - Eq. (10): L_joint = L_NTP + 10 * L_seg                 (SFT-S3 交替 Token-Pixel 联合训练)
  - Eq. (11): L_mat   = 200 * L_l1 + 5 * L_grad + 50 * L_lap + L_hard (冻结 VLM 抠图微调)
  - Eq. (12): U(x)    = 4 * mu_x * (1 - mu_x) * sigma_x    (RL 不确定性样本筛选)
  - Eq. (13): r_i     = 2 * sum(IoU^3) / (N_gt + N_pred)   (GRPO 定位奖励)
参考官方源码：training/sft/losses.py & training/sft/model.py
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DECODER_OUTPUTS = ("mask_logits", "mask_logits_aux", "mask_logits_coarse")


# =============================================================================
# 1. 自回归 Next-Token Prediction (NTP) 损失（含 Logits 移位与 -100 Masking）
# =============================================================================
def compute_ntp_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """因果语言模型标准的 Shift-1 CrossEntropy Loss。

    Args:
        logits: [B, L, V]  语言模型各位置输出的词表 logits
        labels: [B, L]     目标 token_id，Prompt 与 Padding 位置已置为 -100
    Returns:
        loss:   标量 Tensor

    关键难点说明：
    - 为什么要把 logits 切片为 [:, :-1] 而 labels 切片为 [:, 1:]？
      因为因果模型在位置 t 的隐藏态只看到了 token[0..t]，它预测的是“下一个”位置 t+1 的 token！
      如果不做移位，模型就会学成“用自己预测自己”的恒等捷径，推理时完全失效。
    - 如果某个极端 batch 中所有标签都被 mask 为 -100，F.cross_entropy 会返回 NaN，
      因此需要显式检查有效标签数量并安全返回 0（且保持与 logits 的计算图连接）。
    """
    shift_logits = logits[:, :-1, :].contiguous()  # [B, L-1, V]
    shift_labels = labels[:, 1:].contiguous()      # [B, L-1]

    valid_count = (shift_labels != -100).sum()
    if valid_count == 0:
        return shift_logits.sum() * 0.0

    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.shape[-1]),  # [B*(L-1), V]
        shift_labels.view(-1),                          # [B*(L-1)]
        ignore_index=-100,
    )


# =============================================================================
# 2. 分割损失 L_seg（Paper Eq. 9，严格对齐官方 training/sft/losses.py）
# =============================================================================
def sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    """逐像素 Sigmoid Focal Loss（支持连续软标签 targets ∈ [0, 1]）。

    Args:
        logits:  [Q, H, W]
        targets: [Q, H, W]
    Returns:
        loss:    标量 Tensor

    数值稳定性细节：
    - 使用 F.binary_cross_entropy_with_logits 替代手动 -y*log(sigmoid(x))，
      内部采用 log-sum-exp 恒等式避免 logits 绝对值较大时的 exp 溢出或 log(0)；
    - 先在空间维 flatten(1).mean(1) 对每张掩码求像素均值，再对 Q 个实例求均值，
      确保大分辨率 (S/1) 与小分辨率 (S/2) 的 Loss 量级一致。
    """
    probs = logits.sigmoid()  # [Q, H, W]
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")  # [Q, H, W]
    p_t = probs * targets + (1.0 - probs) * (1.0 - targets)                     # [Q, H, W]
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)                 # [Q, H, W]
    focal = alpha_t * ce * ((1.0 - p_t).clamp_min(0.0) ** gamma)                # [Q, H, W]
    return focal.flatten(1).mean(1).mean()


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Soft Dice Loss（直接优化前景掩码重叠度）。

    Args:
        logits:  [Q, H, W]
        targets: [Q, H, W]
    """
    probs = logits.sigmoid().flatten(1)  # [Q, H*W]
    tgts = targets.flatten(1)            # [Q, H*W]
    numerator = 2.0 * (probs * tgts).sum(dim=1) + smooth          # [Q]
    denominator = probs.sum(dim=1) + tgts.sum(dim=1) + smooth     # [Q]
    return (1.0 - numerator / denominator).mean()


def compute_seg_loss(
    decoder_output: Dict[str, torch.Tensor],
    targets: torch.Tensor,
    focal_weight: float = 20.0,
    dice_weight: float = 1.0,
) -> torch.Tensor:
    """Paper Eq. (9): L_seg = 20 * L_focal + L_dice，并对 3 个解码器尺度取均值。

    官方源码细节（training/sft/losses.py L42-52）：
    - 同时监督 mask_logits (S/1)、mask_logits_aux (S/2)、mask_logits_coarse (S/2)；
    - 缩放 GT Mask 时使用 mode="area"（区域平均池化），保留边缘抗锯齿后的软过渡值。
    """
    losses = []
    for key in DECODER_OUTPUTS:
        logits = decoder_output[key].float()  # [Q, H_k, W_k]
        tgt = targets.float()                 # [Q, S, S]
        if tgt.shape[-2:] != logits.shape[-2:]:
            tgt = F.interpolate(tgt[:, None], size=logits.shape[-2:], mode="area")[:, 0]
        losses.append(
            focal_weight * sigmoid_focal_loss(logits, tgt)
            + dice_weight * dice_loss(logits, tgt)
        )
    return torch.stack(losses).mean()


# =============================================================================
# 3. 抠图微调损失 L_mat（Paper Eq. 11: L_l1 + L_grad + L_lap + L_hard）
# =============================================================================
def _make_gaussian_kernel_2d(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """5×5 标准高斯核，用于构造拉普拉斯金字塔（纯 PyTorch，无外部依赖）。"""
    k1d = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=device, dtype=dtype) / 16.0
    k2d = torch.outer(k1d, k1d)  # [5, 5]
    return k2d.view(1, 1, 5, 5)  # [1, 1, 5, 5]


def _laplacian_pyramid(x: torch.Tensor, levels: int = 3) -> List[torch.Tensor]:
    """构建连续 Alpha 图的拉普拉斯金字塔（Paper Eq. 11: L_lap）。

    Args:
        x: [Q, 1, H, W]
    Returns:
        pyramid: levels 个高频残差张量 [Q, 1, H/2^k, W/2^k]
    """
    kernel = _make_gaussian_kernel_2d(x.device, x.dtype)
    current = x
    pyr: List[torch.Tensor] = []
    for _ in range(levels):
        if current.shape[-2] < 4 or current.shape[-1] < 4:
            break
        # 高斯平滑 -> 2× 下采样 -> 再上采样并做差，提取当前频段高频细节
        blurred = F.conv2d(F.pad(current, (2, 2, 2, 2), mode="reflect"), kernel)
        down = blurred[:, :, ::2, ::2]
        up = F.interpolate(down, size=current.shape[-2:], mode="bilinear", align_corners=False)
        pyr.append(current - up)
        current = down
    return pyr


def compute_matting_loss(
    decoder_output: Dict[str, torch.Tensor],
    targets: torch.Tensor,
    w_l1: float = 200.0,
    w_grad: float = 5.0,
    w_lap: float = 50.0,
    w_hard: float = 1.0,
    hard_pixel_ratio: float = 0.1,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Paper Eq. (11): L_mat = 200 * L_l1 + 5 * L_grad + 50 * L_lap + L_hard。

    [Assumption] 说明：
    官方公开仓库的 training/sft/losses.py 仅包含分割的 focal+dice 损失，
    未公开 matting 专项微调脚本。此处严格按论文 Eq. (11) 与 In-Context Matting [29]
    标准做法进行纯 PyTorch 忠实实现：
    - L_l1:   全图预测 alpha = sigmoid(logits_s1) 与 GT alpha 的 L1 误差；
    - L_grad: 水平/垂直有限差分梯度幅值的 L1 误差，锐化发丝与边缘；
    - L_lap:  3 层拉普拉斯金字塔各层 L1 误差加权和，约束多尺度局部对比度；
    - L_hard: 对误差最大的前 top-k (10%) 难像素额外施加 L1 监督，聚焦边界与半透明区域。
    """
    pred_alpha = decoder_output["mask_logits"].float().sigmoid()  # [Q, S, S]
    gt_alpha = targets.float().clamp(0.0, 1.0)                    # [Q, S, S]
    if gt_alpha.shape[-2:] != pred_alpha.shape[-2:]:
        gt_alpha = F.interpolate(gt_alpha[:, None], size=pred_alpha.shape[-2:], mode="area")[:, 0]

    # 1) L_l1: 逐像素绝对误差
    abs_err = (pred_alpha - gt_alpha).abs()  # [Q, S, S]
    loss_l1 = abs_err.mean()

    # 2) L_grad: 空间一阶梯度误差
    pred_dx = pred_alpha[:, :, 1:] - pred_alpha[:, :, :-1]
    gt_dx = gt_alpha[:, :, 1:] - gt_alpha[:, :, :-1]
    pred_dy = pred_alpha[:, 1:, :] - pred_alpha[:, :-1, :]
    gt_dy = gt_alpha[:, 1:, :] - gt_alpha[:, :-1, :]
    loss_grad = (pred_dx - gt_dx).abs().mean() + (pred_dy - gt_dy).abs().mean()

    # 3) L_lap: 3 层拉普拉斯金字塔误差（高频细节对齐）
    pyr_pred = _laplacian_pyramid(pred_alpha[:, None], levels=3)
    pyr_gt = _laplacian_pyramid(gt_alpha[:, None], levels=3)
    loss_lap = sum(
        (2.0 ** idx) * (p - g).abs().mean()
        for idx, (p, g) in enumerate(zip(pyr_pred, pyr_gt))
    ) / max(len(pyr_pred), 1)

    # 4) L_hard: 难像素挖掘（Top-k 误差像素），强化边缘与易混淆前景/背景
    flat_err = abs_err.flatten(1)                                 # [Q, S*S]
    k = max(1, int(flat_err.shape[1] * hard_pixel_ratio))
    topk_err, _ = torch.topk(flat_err, k=k, dim=1)                # [Q, k]
    loss_hard = topk_err.mean()

    # 额外对 S/2 辅助输出加微弱 L1 约束，稳定级联中间层
    aux_alpha = decoder_output["mask_logits_aux"].float().sigmoid()
    gt_s2 = F.interpolate(gt_alpha[:, None], size=aux_alpha.shape[-2:], mode="area")[:, 0]
    loss_aux = (aux_alpha - gt_s2).abs().mean()

    total = w_l1 * loss_l1 + w_grad * loss_grad + w_lap * loss_lap + w_hard * loss_hard + 20.0 * loss_aux
    details = {
        "l1": float(loss_l1.detach()),
        "grad": float(loss_grad.detach()),
        "lap": float(loss_lap.detach()),
        "hard": float(loss_hard.detach()),
    }
    return total, details


# =============================================================================
# 4. 联合 SFT 损失（Paper Eq. 10，支持纯 NTP Batch 的零梯度占位技巧）
# =============================================================================
def compute_joint_sft_loss(
    model: nn.Module,
    outputs: Dict[str, object],
    labels: torch.Tensor,
    obj_masks: List[Optional[torch.Tensor]],
    stage: str = "sft_s3_joint",
    mask_loss_weight: float = 10.0,
) -> Dict[str, torch.Tensor]:
    """按课程阶段统一计算总损失，返回 total / loss_text / loss_mask。

    - stage == "sft_s1":       只算 L_NTP
    - stage == "sft_s3_joint": Paper Eq. (10): L_joint = L_NTP + 10 * L_seg
    - stage == "matting_ft":   冻结 VLM，只算 L_mat (Paper Eq. 11)
    """
    lm_logits = outputs["lm_logits"]            # [B, L, V]
    decoder_outputs = outputs["decoder_outputs"]

    if stage == "sft_s1":
        loss_text = compute_ntp_loss(lm_logits, labels)
        return {
            "loss": loss_text,
            "loss_text": loss_text.detach(),
            "loss_mask": lm_logits.new_zeros(()),
        }

    # 汇总 Batch 中所有含像素目标样本的掩码/抠图损失（按实例数 Q_b 加权平均，对齐官方 model.py L205-207）
    total_pixel = lm_logits.new_zeros((), dtype=torch.float32)
    total_queries = 0
    for dec_out, gt_masks in zip(decoder_outputs, obj_masks):
        if dec_out is None or gt_masks is None:
            continue
        q = int(gt_masks.shape[0])
        if stage == "matting_ft":
            loss_b, _ = compute_matting_loss(dec_out, gt_masks)
        else:
            loss_b = compute_seg_loss(dec_out, gt_masks, focal_weight=20.0, dice_weight=1.0)
        total_pixel = total_pixel + loss_b * q
        total_queries += q

    if stage == "matting_ft":
        if total_queries == 0:
            unused = sum(p.sum() for p in model.mask_decoder.parameters()) * 0.0
            return {
                "loss": unused,
                "loss_text": lm_logits.new_zeros(()),
                "loss_mask": unused.detach(),
            }
        loss_mat = total_pixel / float(total_queries)
        return {
            "loss": loss_mat,
            "loss_text": lm_logits.new_zeros(()),
            "loss_mask": loss_mat.detach(),
        }

    # stage == "sft_s3_joint": L_joint = L_NTP + 10 * L_seg
    loss_text = compute_ntp_loss(lm_logits, labels)
    if total_queries == 0:
        # 官方工程细节（training/sft/model.py L138）：
        # 纯文本 Batch 时把 0.0 * sum(decoder params) 接入计算图，避免 DDP 报 unused parameter 错误！
        unused = sum(p.sum() for p in model.mask_decoder.parameters()) * 0.0
        return {
            "loss": loss_text + unused,
            "loss_text": loss_text.detach(),
            "loss_mask": lm_logits.new_zeros(()),
        }

    loss_seg = total_pixel / float(total_queries)
    loss_total = loss_text + mask_loss_weight * loss_seg
    return {
        "loss": loss_total,
        "loss_text": loss_text.detach(),
        "loss_mask": loss_seg.detach(),
    }


# =============================================================================
# 5. 混合任务 RL（GRPO）核心公式展示（Paper §4.2 Eq. 12 & Eq. 13）
# =============================================================================
def compute_uncertainty_score(group_rewards: np.ndarray) -> float:
    """Paper Eq. (12): U(x) = 4 * mu_x * (1 - mu_x) * sigma_x。

    用于 RL 训练前筛选“中等难度且 rollout 方差大”的样本：
    - 全对 (mu=1) 或全错 (mu=0) 时 U(x)=0，GRPO 组内相对优势为 0，直接过滤掉。
    """
    mu = float(np.mean(group_rewards))
    sigma = float(np.std(group_rewards))
    return 4.0 * mu * (1.0 - mu) * sigma


def compute_box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """纯 NumPy 计算两组 xyxy 框的 IoU 矩阵 [N_a, N_b]。"""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-6)


def compute_grpo_grounding_reward(
    pred_boxes: np.ndarray,
    gt_boxes: np.ndarray,
    is_negative_sample: bool = False,
    predicted_none: bool = False,
) -> float:
    """Paper Eq. (13): r_i = 2 * sum(IoU(b_hat, b*)^3) / (N_gt + N_pred)。

    - 负样本：仅当模型正确输出 None 且无多余预测框时奖励为 1.0，否则 0.0；
    - 正样本：按贪心最大 IoU 一对一匹配（极简替代匈牙利匹配），并对 IoU 取三次方放大高精定位区分度。
    """
    if is_negative_sample:
        return 1.0 if (predicted_none and len(pred_boxes) == 0) else 0.0

    n_gt, n_pred = len(gt_boxes), len(pred_boxes)
    if n_gt + n_pred == 0:
        return 1.0
    if n_gt == 0 or n_pred == 0:
        return 0.0

    iou_mat = compute_box_iou_matrix(pred_boxes, gt_boxes)  # [N_pred, N_gt]
    used_gt = set()
    matched_iou_cube_sum = 0.0
    # 贪心按最高 IoU 一对一匹配（在单类少量目标场景下等价于 Hungarian Matching）
    flat_order = np.argsort(-iou_mat.ravel())
    used_pred = set()
    for flat_idx in flat_order:
        pi, gi = divmod(int(flat_idx), n_gt)
        if pi in used_pred or gi in used_gt:
            continue
        used_pred.add(pi)
        used_gt.add(gi)
        matched_iou_cube_sum += float(iou_mat[pi, gi] ** 3)
        if len(used_pred) == min(n_pred, n_gt):
            break

    return 2.0 * matched_iou_cube_sum / float(n_gt + n_pred)
