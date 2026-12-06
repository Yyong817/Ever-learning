"""
PF-RPN 极简复现 - 损失函数与匈牙利匹配 (loss.py)
================================================
严格忠实于官方 `grounding_dino_head.py` (L606-720) 与配置文件 `pf-rpn_coco-imagenet.py`：
1. 纯 PyTorch 手写边界框转换与 GIoU（不依赖 torchvision/mmcv 黑盒算子，真正理解几何公式）。
2. 透明实现 DETR/DINO 风格的匈牙利二分图匹配（HungarianMatcher）：
   Cost = 2.0 * BinaryFocalCost + 5.0 * L1Cost + 2.0 * GIoUCost。
3. 精准还原 PF-RPN 核心创新损失 —— Centerness L1 Loss (L_ctr, weight=5.0)：
   - 仅对正样本计算，Target 在 `torch.no_grad()` 内计算；
   - 公式：c_i = sqrt( (min(t, b) / max(t, b)) * (min(l, r) / max(l, r)) )，分母加 1e-12 防除零。
4. 总损失 = 1.0 * L_cls(Focal) + 5.0 * L_bbox(L1) + 2.0 * L_iou(GIoU) + 5.0 * L_ctr(Centerness L1)，
   同时作用在 Encoder 两阶段提议输出 和 每一层 Decoder 输出上。
"""

from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import Tensor


# ==============================================================================
# 1. 边界框几何与 GIoU 工具（纯 PyTorch 向量化实现）
# ==============================================================================
def box_cxcywh_to_xyxy(boxes: Tensor) -> Tensor:
    """[*, 4] (cx, cy, w, h) -> [*, 4] (x1, y1, x2, y2)。"""
    cx, cy, w, h = boxes.unbind(-1)
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    return torch.stack([x1, y1, x2, y2], dim=-1)


def box_area(boxes_xyxy: Tensor) -> Tensor:
    """[N, 4] -> [N] 计算框面积（clamp 防负面积）。"""
    w = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]).clamp(min=0.0)
    h = (boxes_xyxy[:, 3] - boxes_xyxy[:, 1]).clamp(min=0.0)
    return w * h


def generalized_box_iou(boxes1: Tensor, boxes2: Tensor) -> Tensor:
    """计算两组 xyxy 框之间的两两 GIoU 矩阵。

    Args:
        boxes1: [N, 4] (x1, y1, x2, y2)
        boxes2: [M, 4] (x1, y1, x2, y2)
    Returns:
        giou:   [N, M] ∈ [-1, 1]
    """
    area1 = box_area(boxes1)  # [N]
    area2 = box_area(boxes2)  # [M]

    # 广播计算两两交集：[N, 1, 2] vs [1, M, 2] -> [N, M, 2]
    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])  # 交集左上角
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])  # 交集右下角
    wh = (rb - lt).clamp(min=0.0)                             # [N, M, 2]
    inter = wh[:, :, 0] * wh[:, :, 1]                         # [N, M]

    union = area1[:, None] + area2[None, :] - inter + 1e-7    # [N, M] 防除零
    iou = inter / union                                       # [N, M]

    # 计算最小外接闭包框 C（enclosing box）：即使两框不相交，GIoU 也能提供拉近梯度！
    enclose_lt = torch.min(boxes1[:, None, :2], boxes2[None, :, :2])
    enclose_rb = torch.max(boxes1[:, None, 2:], boxes2[None, :, 2:])
    enclose_wh = (enclose_rb - enclose_lt).clamp(min=0.0)
    enclose_area = enclose_wh[:, :, 0] * enclose_wh[:, :, 1] + 1e-7  # [N, M]

    giou = iou - (enclose_area - union) / enclose_area        # [N, M]
    return giou


def aligned_giou_loss(pred_xyxy: Tensor, gt_xyxy: Tensor) -> Tensor:
    """成对对齐样本 [P, 4] 与 [P, 4] 的逐样本 GIoU Loss (= 1 - GIoU)。"""
    if pred_xyxy.numel() == 0:
        return pred_xyxy.sum() * 0.0

    # 交集
    lt = torch.max(pred_xyxy[:, :2], gt_xyxy[:, :2])          # [P, 2]
    rb = torch.min(pred_xyxy[:, 2:], gt_xyxy[:, 2:])          # [P, 2]
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[:, 0] * wh[:, 1]                               # [P]

    union = box_area(pred_xyxy) + box_area(gt_xyxy) - inter + 1e-7
    iou = inter / union

    # 外接闭包框
    enclose_lt = torch.min(pred_xyxy[:, :2], gt_xyxy[:, :2])
    enclose_rb = torch.max(pred_xyxy[:, 2:], gt_xyxy[:, 2:])
    enclose_wh = (enclose_rb - enclose_lt).clamp(min=0.0)
    enclose_area = enclose_wh[:, 0] * enclose_wh[:, 1] + 1e-7

    giou = iou - (enclose_area - union) / enclose_area        # [P]
    return 1.0 - giou                                         # [P]


# ==============================================================================
# 2. 数值稳定的 Sigmoid Binary Focal Loss
# ==============================================================================
def sigmoid_focal_loss(
    logits: Tensor,
    targets: Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> Tensor:
    """逐元素二值 Focal Loss（官方配置：alpha=0.25, gamma=2.0）。

    新手关键细节：
    - 使用 F.binary_cross_entropy_with_logits 内部融合 log-sigmoid，避免手动 log(sigmoid(x)) 溢出 NaN！
    - p_t = p (y=1) 或 1-p (y=0)，调制因子 (1 - p_t)^gamma 自动降低大量简单背景负样本的权重。
    """
    prob = logits.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = alpha_t * ((1.0 - p_t) ** gamma) * ce_loss
    return loss


# ==============================================================================
# 3. 匈牙利二分图匹配器 (HungarianMatcher)
# 对应官方 grounding_dino_swin-b_pf-rpn_base.py L95-101
# ==============================================================================
class HungarianMatcher(nn.Module):
    """把每张图的 Q 个预测框与 M 个 GT 框做全局最优 1 对 1 匹配（无重复匹配）。"""

    def __init__(
        self,
        cost_cls: float = 2.0,
        cost_bbox: float = 5.0,
        cost_giou: float = 2.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.cost_cls = cost_cls
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

    @torch.no_grad()
    def forward(
        self,
        cls_logits: Tensor,
        bbox_preds: Tensor,
        targets: List[Dict[str, Any]],
    ) -> List[Tuple[Tensor, Tensor]]:
        """
        注意：匹配过程只在 `torch.no_grad()` 下进行，离散索引分配本身不可微！

        Args:
            cls_logits: [B, Q, 3]
            bbox_preds: [B, Q, 4] 归一化 cxcywh
            targets:    长度 B 的列表，每项含 boxes [M, 4] 和 positive_maps [M, 3]
        Returns:
            indices:    长度 B 的列表，每项为 (src_idx [K], tgt_idx [K])
        """
        B, Q, _ = cls_logits.shape
        device = cls_logits.device
        indices: List[Tuple[Tensor, Tensor]] = []

        for b in range(B):
            gt_boxes = targets[b]["boxes"].to(device)                 # [M, 4]
            gt_pos_maps = targets[b]["positive_maps"].to(device)      # [M, 3], 每行 [0, 1, 0]
            M = gt_boxes.shape[0]
            if M == 0:
                empty = torch.empty(0, dtype=torch.long, device=device)
                indices.append((empty, empty))
                continue

            # 1) 分类匹配代价（针对正类 token 索引 1 的 Binary Focal Cost）
            out_prob = cls_logits[b].sigmoid()                        # [Q, 3]
            eps = 1e-8
            neg_cost = (1.0 - self.focal_alpha) * (out_prob ** self.focal_gamma) * (-torch.log(1.0 - out_prob + eps))
            pos_cost = self.focal_alpha * ((1.0 - out_prob) ** self.focal_gamma) * (-torch.log(out_prob + eps))
            # 利用矩阵乘法计算每个 query 与每个 gt 的正 token 代价差：[Q, 3] @ [3, M] -> [Q, M]
            pos_weight = gt_pos_maps / gt_pos_maps.sum(dim=-1, keepdim=True).clamp(min=1.0)
            cost_class = (pos_cost - neg_cost) @ pos_weight.T         # [Q, M]

            # 2) L1 坐标距离代价：[Q, 4] vs [M, 4] -> [Q, M]
            cost_bbox = torch.cdist(bbox_preds[b], gt_boxes, p=1)     # [Q, M]

            # 3) GIoU 代价 (= -GIoU，越小越好)：[Q, M]
            pred_xyxy = box_cxcywh_to_xyxy(bbox_preds[b])             # [Q, 4]
            gt_xyxy = box_cxcywh_to_xyxy(gt_boxes)                    # [M, 4]
            cost_giou = -generalized_box_iou(pred_xyxy, gt_xyxy)      # [Q, M]

            # 总代价矩阵 C: [Q, M]
            C = self.cost_cls * cost_class + self.cost_bbox * cost_bbox + self.cost_giou * cost_giou
            C_np = C.cpu().numpy()

            # 调用 SciPy 匈牙利算法求全局最小总代价配对
            row_ind, col_ind = linear_sum_assignment(C_np)
            indices.append((
                torch.as_tensor(row_ind, dtype=torch.long, device=device),
                torch.as_tensor(col_ind, dtype=torch.long, device=device),
            ))
        return indices


# ==============================================================================
# 4. PF-RPN 核心创新损失：Centerness Target 计算 + Multi-Task Loss
# 对应论文 Eq. (Centerness) & 官方 grounding_dino_head.py L681-715
# ==============================================================================
@torch.no_grad()
def compute_centerness_targets(pred_xyxy_pos: Tensor, gt_xyxy_pos: Tensor) -> Tensor:
    """计算正样本预测框中心相对于对应 GT 框的 Centerness 真值 c_i ∈ [0, 1]。

    Paper Formula (与官方 grounding_dino_head.py L688-702 逐行一致):
        pred_ctr = (cx_pred, cy_pred)
        l = max(cx_pred - x1_gt, 0),  t = max(cy_pred - y1_gt, 0)
        r = max(x2_gt - cx_pred, 0),  b = max(y2_gt - cy_pred, 0)
        c_i = sqrt( (min(t, b) / (max(t, b) + 1e-12)) * (min(l, r) / (max(l, r) + 1e-12)) )

    为什么在 `torch.no_grad()` 下计算？
    - Centerness Target 是监督信号真值，不需要也不应该把中心度损失的梯度反传去扭曲预测框坐标。
    为什么 l, t, r, b 要 `.clamp(min=0)`？
    - 一旦预测框中心落到 GT 框外面，对应边距离为负，clamp 成 0 后乘积直接为 0，明确惩罚偏移中心！
    """
    if pred_xyxy_pos.numel() == 0:
        return pred_xyxy_pos.new_zeros((0,))

    pred_ctr = 0.5 * (pred_xyxy_pos[:, :2] + pred_xyxy_pos[:, 2:])  # [P, 2] (cx, cy)

    l = (pred_ctr[:, 0] - gt_xyxy_pos[:, 0]).clamp(min=0.0)         # [P]
    t = (pred_ctr[:, 1] - gt_xyxy_pos[:, 1]).clamp(min=0.0)         # [P]
    r = (gt_xyxy_pos[:, 2] - pred_ctr[:, 0]).clamp(min=0.0)         # [P]
    b = (gt_xyxy_pos[:, 3] - pred_ctr[:, 1]).clamp(min=0.0)         # [P]

    tb_min = torch.min(t, b)
    tb_max = torch.max(t, b) + 1e-12
    lr_min = torch.min(l, r)
    lr_max = torch.max(l, r) + 1e-12

    centerness_target = torch.sqrt((tb_min / tb_max) * (lr_min / lr_max))  # [P] ∈ [0, 1]
    return centerness_target


class PFRPNLoss(nn.Module):
    """PF-RPN 多任务总损失：
    对 Encoder 两阶段输出 + 每一层 Decoder 输出分别执行匈牙利匹配并累加 4 项损失：
      - loss_cls  (Binary Focal Loss, weight=1.0)
      - loss_bbox (Normalized cxcywh L1 Loss, weight=5.0)
      - loss_iou  (GIoU Loss, weight=2.0)
      - loss_ctr  (PF-RPN Centerness L1 Loss, weight=5.0)
    """

    def __init__(
        self,
        weight_cls: float = 1.0,
        weight_bbox: float = 5.0,
        weight_iou: float = 2.0,
        weight_ctr: float = 5.0,
    ) -> None:
        super().__init__()
        self.weight_cls = weight_cls
        self.weight_bbox = weight_bbox
        self.weight_iou = weight_iou
        self.weight_ctr = weight_ctr
        self.matcher = HungarianMatcher(cost_cls=2.0, cost_bbox=5.0, cost_giou=2.0)

    def _loss_single_layer(
        self,
        cls_logits: Tensor,
        bbox_preds: Tensor,
        conf_preds: Tensor,
        targets: List[Dict[str, Any]],
    ) -> Dict[str, Tensor]:
        """计算单层输出（单个 Decoder 层或 Encoder 输出）的 4 项损失。"""
        B, Q, num_tokens = cls_logits.shape
        device = cls_logits.device

        # 1. 匈牙利匹配
        indices = self.matcher(cls_logits, bbox_preds, targets)

        # 2. 构造分类真值张量 labels: [B, Q, 3]
        #    未匹配位置全为 [0, 0, 0]（背景），匹配位置赋值为 [0, 1, 0]（object 正类）
        labels = torch.zeros((B, Q, num_tokens), dtype=torch.float32, device=device)

        pos_pred_boxes_list, pos_gt_boxes_list, pos_conf_preds_list = [], [], []
        num_total_pos = 0

        for b, (src_idx, tgt_idx) in enumerate(indices):
            if len(src_idx) == 0:
                continue
            gt_boxes = targets[b]["boxes"].to(device)               # [M, 4]
            gt_pos_maps = targets[b]["positive_maps"].to(device)    # [M, 3]

            labels[b, src_idx] = gt_pos_maps[tgt_idx]               # 填入 [0, 1, 0]
            pos_pred_boxes_list.append(bbox_preds[b, src_idx])      # [K, 4]
            pos_gt_boxes_list.append(gt_boxes[tgt_idx])             # [K, 4]
            pos_conf_preds_list.append(conf_preds[b, src_idx, 0])   # [K]
            num_total_pos += len(src_idx)

        norm_factor = max(float(num_total_pos), 1.0)

        # 3. 对比分类 Focal Loss（对全部 B * Q * 3 个位置计算，按正样本数归一化）
        loss_cls = sigmoid_focal_loss(cls_logits, labels).sum() / norm_factor

        # 4. 正样本边界框 L1 Loss、GIoU Loss、Centerness L1 Loss
        if num_total_pos > 0:
            pos_pred_boxes = torch.cat(pos_pred_boxes_list, dim=0)  # [P, 4] (cx, cy, w, h)
            pos_gt_boxes = torch.cat(pos_gt_boxes_list, dim=0)      # [P, 4] (cx, cy, w, h)
            pos_conf_preds = torch.cat(pos_conf_preds_list, dim=0)  # [P] ∈ (0, 1)

            loss_bbox = F.l1_loss(pos_pred_boxes, pos_gt_boxes, reduction="sum") / norm_factor

            pred_xyxy = box_cxcywh_to_xyxy(pos_pred_boxes)          # [P, 4]
            gt_xyxy = box_cxcywh_to_xyxy(pos_gt_boxes)              # [P, 4]
            loss_iou = aligned_giou_loss(pred_xyxy, gt_xyxy).sum() / norm_factor

            # PF-RPN 核心创新：Centerness L1 监督（仅监督正样本，按 num_total_pos 归一化）
            ctr_targets = compute_centerness_targets(pred_xyxy, gt_xyxy)  # [P]
            loss_ctr = F.l1_loss(pos_conf_preds, ctr_targets, reduction="sum") / norm_factor
        else:
            zero = cls_logits.sum() * 0.0
            loss_bbox, loss_iou, loss_ctr = zero, zero, zero

        return {
            "loss_cls": self.weight_cls * loss_cls,
            "loss_bbox": self.weight_bbox * loss_bbox,
            "loss_iou": self.weight_iou * loss_iou,
            "loss_ctr": self.weight_ctr * loss_ctr,
        }

    def forward(
        self, outputs: Dict[str, Tensor], targets: List[Dict[str, Any]]
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """聚合 Encoder 两阶段损失与全部 Decoder 层损失。"""
        loss_dict: Dict[str, Tensor] = {}

        # A) Encoder 两阶段提议损失（直接监督 CG-QS 的初始框与中心度分支！）
        enc_losses = self._loss_single_layer(
            outputs["enc_cls_logits"],
            outputs["enc_bbox_preds"],
            outputs["enc_conf_preds"],
            targets,
        )
        for k, v in enc_losses.items():
            loss_dict[f"enc_{k}"] = v

        # B) 所有 Decoder 层的逐层深监督损失（Deep Supervision）
        num_dec = outputs["all_cls_logits"].shape[0]
        for lid in range(num_dec):
            dec_losses = self._loss_single_layer(
                outputs["all_cls_logits"][lid],
                outputs["all_bbox_preds"][lid],
                outputs["all_conf_preds"][lid],
                targets,
            )
            prefix = f"d{lid}_" if lid < num_dec - 1 else ""  # 最后一层直接叫 loss_cls / loss_bbox 等
            for k, v in dec_losses.items():
                loss_dict[f"{prefix}{k}"] = v

        total_loss = sum(loss_dict.values())
        return total_loss, loss_dict
