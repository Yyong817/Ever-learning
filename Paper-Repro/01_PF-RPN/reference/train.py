"""
PF-RPN 极简复现 - 训练 / 选择性微调 / 评估 / 可视化主脚本 (train.py)
====================================================================
学习重点（覆盖 PyTorch + NumPy + TensorBoard + Matplotlib 完整工程闭环）：
1. 固定随机种子、自动设备选择（CUDA / CPU）、梯度裁剪（max_norm=0.1）。
2. 选择性冻结与微调（apply_selective_finetune，对应官方 SelectiveFinetuneHook）+
   分层学习率参数组（build_param_groups，对应官方 paramwise_cfg）：
   - 先用 --mode full 从零训练一个基础模型并保存 checkpoint；
   - 再用 --mode selective_finetune 加载权重，冻结 Backbone/Encoder/Decoder，仅微调 PF-RPN 核心模块！
3. 纯 NumPy 实现 PF-RPN 论文主指标：无提示平均召回率 Average Recall (AR@K, IoU 0.50:0.95)。
4. TensorBoard 实时记录 Loss / LR / Grad Norm（若当前环境未装 tensorboard，自动优雅降级，不报错）。
5. Matplotlib 面向对象 API (fig, ax) 绘制两张诊断图：
   - outputs/training_curves.png：总损失、4 项分损失、梯度范数、学习率与 AR 曲线；
   - outputs/predictions_and_csp.png：预测框 vs GT 框对比 + CSP 相似度热力图 + SIA MoE 路由柱状图。

运行示例：
  python train.py --epochs 15 --batch-size 8 --mode full
  python train.py --epochs 5 --batch-size 8 --mode selective_finetune --resume outputs/pfrpn_latest.pth
"""

import argparse
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # 非交互式后端，确保命令行无弹窗稳定保存高清图片
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import build_dataloaders, cxcywh_norm_to_xyxy_pixel
from loss import PFRPNLoss
from model import PFRPN

# 优雅导入 TensorBoard：安装后自动启用，未安装也不影响本地运行学习
try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    SummaryWriter = None
    HAS_TENSORBOARD = False


# ==============================================================================
# 1. 随机种子与日志工具
# ==============================================================================
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# 2. 选择性冻结微调 & 分层学习率（对应官方 SelectiveFinetuneHook + paramwise_cfg）
# ==============================================================================
def apply_selective_finetune(model: PFRPN, mode: str = "full") -> Tuple[int, int]:
    """根据训练模式设置各模块 requires_grad，并返回 (可训练参数量, 总参数量)。

    - mode == 'full'：端到端全量训练（适合本 Toy 数据集从零快速验证）。
    - mode == 'selective_finetune'：严格复现论文图 1 (model.png) 与官方 SelectiveFinetuneHook：
        • 冻结 (Frozen)：backbone, encoder, decoder
        • 可训练 (Trainable)：sia (learnable_text_embedding / vis_proj / router / meta_net),
                              cg_qs, query_embedding, cls_branches, reg_branches, conf_branches
    """
    trainable_keywords = (
        "sia.",
        "cg_qs.",
        "query_embedding",
        "ref_point_head",
        "cls_branches",
        "reg_branches",
        "conf_branches",
    )

    for name, param in model.named_parameters():
        if mode == "full":
            param.requires_grad = True
        elif mode == "selective_finetune":
            param.requires_grad = any(kw in name for kw in trainable_keywords)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    return trainable_params, total_params


def build_param_groups(
    model: PFRPN, base_lr: float = 3e-4, weight_decay: float = 1e-4
) -> List[Dict[str, Any]]:
    """构造分层学习率参数组（1:1 对齐官方 pf-rpn_coco-imagenet.py paramwise_cfg 思想）：
    - router / conf_branches：1.0x base_lr（新引入模块，学得快）
    - meta_net / learnable_text_embedding：0.1x base_lr（微调伪文本适配器，防剧烈震荡）
    - backbone：0.5x base_lr（保护底层视觉特征）
    - bias / LayerNorm / GroupNorm / level_embed：weight_decay = 0.0（不施加 L2 衰减）
    """
    groups: Dict[Tuple[float, float], List[nn.Parameter]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # 决定学习率倍率
        if ("meta_net" in name) or ("learnable_text_embedding" in name):
            lr_mult = 0.1
        elif "backbone" in name:
            lr_mult = 0.5
        elif ("router" in name) or ("conf_branches" in name):
            lr_mult = 1.0
        else:
            lr_mult = 1.0

        # 决定权重衰减：1D 参数（bias、Norm 缩放）和位置/尺度嵌入不做 weight_decay
        no_decay = (param.ndim <= 1) or name.endswith(".bias") or ("pos" in name) or ("level_embed" in name)
        wd = 0.0 if no_decay else weight_decay

        key = (base_lr * lr_mult, wd)
        groups.setdefault(key, []).append(param)

    param_groups = [
        {"params": params, "lr": lr, "weight_decay": wd}
        for (lr, wd), params in groups.items()
    ]
    return param_groups


# ==============================================================================
# 3. 纯 NumPy 实现 PF-RPN 论文主指标：Average Recall (AR@K)
# ==============================================================================
def compute_iou_matrix_np(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """纯 NumPy 广播计算 [N, 4] 与 [M, 4] (xyxy) 的两两 IoU 矩阵 [N, M]。"""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)

    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])  # [N, M, 2]
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])  # [N, M, 2]
    wh = np.maximum(0.0, rb - lt)                              # [N, M, 2]
    inter = wh[:, :, 0] * wh[:, :, 1]                          # [N, M]

    area1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    area2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])
    union = area1[:, None] + area2[None, :] - inter + 1e-6
    return inter / union


@torch.no_grad()
def evaluate_average_recall(
    model: PFRPN,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    topk: int = 10,
) -> float:
    """评估 COCO 风格的无类别 Average Recall (AR@topk, IoU 阈值 0.50:0.05:0.95 平均)。"""
    model.eval()
    iou_thresholds = np.linspace(0.50, 0.95, 10)
    total_gt = 0
    recalled_per_thr = np.zeros(len(iou_thresholds), dtype=np.float64)

    for images, targets in dataloader:
        images = images.to(device)
        preds = model.predict(images, score_mode="both")

        for pred, tgt in zip(preds, targets):
            H, W = tgt["img_size"]
            gt_xyxy = tgt["boxes_xyxy"].numpy()                                 # [M, 4]
            pred_cxcywh = pred["boxes"][:topk].cpu().numpy()                    # [K, 4]
            pred_xyxy = cxcywh_norm_to_xyxy_pixel(pred_cxcywh, img_w=W, img_h=H)# [K, 4]

            if len(gt_xyxy) == 0:
                continue
            total_gt += len(gt_xyxy)

            # 对每个 GT 框找前 topk 个提议框中与之 IoU 最大的值（1 对多召回评估）
            iou_mat = compute_iou_matrix_np(pred_xyxy, gt_xyxy)                 # [K, M]
            max_iou_per_gt = iou_mat.max(axis=0)                                # [M]
            for ti, thr in enumerate(iou_thresholds):
                recalled_per_thr[ti] += np.sum(max_iou_per_gt >= thr)

    if total_gt == 0:
        return 0.0
    recalls = recalled_per_thr / total_gt
    return float(recalls.mean() * 100.0)  # 返回百分比 AR ∈ [0, 100]


# ==============================================================================
# 4. Matplotlib 可视化：训练曲线 + 预测框/CSP热力图/MoE路由诊断图
# ==============================================================================
def plot_training_curves(history: Dict[str, List[float]], save_path: Path) -> None:
    """使用 Matplotlib 面向对象 API (fig, ax) 绘制 2×2 训练监控面板。"""
    epochs = np.arange(1, len(history["total_loss"]) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=130)
    fig.suptitle("PF-RPN Minimal Reproduction - Training Diagnostics", fontsize=14, fontweight="bold")

    # 子图 1：Total Loss
    ax = axes[0, 0]
    ax.plot(epochs, history["total_loss"], marker="o", color="#1f77b4", linewidth=2, label="Total Loss")
    ax.set_title("Total Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    # 子图 2：4 项核心子损失（最后一层 Decoder）
    ax = axes[0, 1]
    ax.plot(epochs, history["loss_cls"], label="Cls (Focal)", linewidth=1.8)
    ax.plot(epochs, history["loss_bbox"], label="BBox (L1)", linewidth=1.8)
    ax.plot(epochs, history["loss_iou"], label="IoU (GIoU)", linewidth=1.8)
    ax.plot(epochs, history["loss_ctr"], label="Centerness (L1)", linewidth=2.0, linestyle="--")
    ax.set_title("Sub-Losses (Last Decoder Layer)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    # 子图 3：Gradient Norm（监控梯度稳定性的核心调试指标）
    ax = axes[1, 0]
    ax.plot(epochs, history["grad_norm"], marker="s", color="#d62728", linewidth=1.8, label="Pre-Clip Grad Norm")
    ax.set_title("Gradient L2 Norm")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("L2 Norm")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    # 子图 4：验证集 AR@10（源域 vs 未见跨域）+ 学习率双 Y 轴
    ax = axes[1, 1]
    ax.plot(epochs, history["val_ar10"], marker="o", color="#2ca02c", linewidth=2, label="Source Val AR@10 (%)")
    ax.plot(epochs, history["cross_ar10"], marker="^", color="#9467bd", linewidth=2, label="Cross-Domain AR@10 (%)")
    ax.set_title("Average Recall (AR@10) & Learning Rate")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("AR@10 (%)")
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.4)

    ax_lr = ax.twinx()
    ax_lr.plot(epochs, history["lr"], color="#ff7f0e", linestyle=":", linewidth=1.6, label="LR (max group)")
    ax_lr.set_ylabel("Learning Rate", color="#ff7f0e")
    ax_lr.tick_params(axis="y", labelcolor="#ff7f0e")

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_lr.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


@torch.no_grad()
def plot_predictions_and_internals(
    model: PFRPN,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    save_path: Path,
    top_vis: int = 4,
) -> None:
    """三联诊断可视化：
    (左) 输入图 + 绿色虚线 GT 框 + 红色实线 Top-K 预测框（标注 cls/ctr 分数）；
    (中) CSP 级联自提示模块在最高分辨率特征图上的余弦相似度热力图；
    (右) SIA 稀疏 MoE Router 对 4 个尺度的打分柱状图（标出 Top-2 选中尺度）。
    """
    model.eval()
    images, targets = next(iter(dataloader))
    preds = model.predict(images[:1].to(device), score_mode="both")
    pred = preds[0]
    tgt = targets[0]

    H, W = tgt["img_size"]
    img_np = tgt["raw_image"].permute(1, 2, 0).numpy()  # [H, W, 3] ∈ [0, 1]
    gt_xyxy = tgt["boxes_xyxy"].numpy()                 # [M, 4]

    k = min(top_vis, len(pred["boxes"]))
    pred_xyxy = cxcywh_norm_to_xyxy_pixel(pred["boxes"][:k].cpu().numpy(), img_w=W, img_h=H)
    cls_s = pred["cls_scores"][:k].cpu().numpy()
    ctr_s = pred["conf_scores"][:k].cpu().numpy()

    # 上采样 CSP 相似度图到原图大小 [H, W]
    sim_map = pred["csp_sim_map"].unsqueeze(0).unsqueeze(0)  # [1, 1, H_0, W_0]
    sim_up = F.interpolate(sim_map, size=(H, W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    router_w = pred["router_weights"].cpu().numpy()          # [L]
    top2_idx = np.argsort(router_w)[-2:]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=130)
    fig.suptitle("PF-RPN Visual Inspection: Proposals, CSP Heatmap & SIA MoE Router", fontsize=13, fontweight="bold")

    # 1) 预测框 vs GT 框
    ax = axes[0]
    ax.imshow(img_np)
    for x1, y1, x2, y2 in gt_xyxy:
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor="#00ff00", facecolor="none", linestyle="--")
        ax.add_patch(rect)
    for i, (x1, y1, x2, y2) in enumerate(pred_xyxy):
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.8, edgecolor="#ff3333", facecolor="none")
        ax.add_patch(rect)
        ax.text(
            x1, max(2, y1 - 3), f"#{i+1} c:{cls_s[i]:.2f} ctr:{ctr_s[i]:.2f}",
            color="white", fontsize=7, bbox=dict(facecolor="#ff3333", alpha=0.75, pad=1, edgecolor="none")
        )
    ax.set_title("Green(--): GT | Red: Top Proposals")
    ax.axis("off")

    # 2) CSP 余弦相似度热力图叠加
    ax = axes[1]
    ax.imshow(img_np)
    hm = ax.imshow(sim_up, cmap="jet", alpha=0.50)
    fig.colorbar(hm, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("CSP Cosine Similarity Map (L0)")
    ax.axis("off")

    # 3) SIA MoE Router 4 尺度权重柱状图
    ax = axes[2]
    levels = [f"L{i}\n(/{8 * (2**i)})" for i in range(len(router_w))]
    colors = ["#ff7f0e" if i in top2_idx else "#aec7e8" for i in range(len(router_w))]
    bars = ax.bar(levels, router_w, color=colors, edgecolor="#333333")
    for bar, val in zip(bars, router_w):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_title("SIA MoE Router Logits (Orange = Top-2)")
    ax.set_ylabel("Router Score")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


# ==============================================================================
# 5. 主训练循环
# ==============================================================================
def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Config] Device={device} | Mode={args.mode} | Epochs={args.epochs} | BatchSize={args.batch_size}")

    # 1. 构建数据加载器（源域训练/验证 + 未见跨域测试）
    train_loader, val_loader, cross_loader = build_dataloaders(
        train_size=args.train_size,
        val_size=args.val_size,
        img_size=args.img_size,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    # 2. 构建模型与损失
    model = PFRPN(
        embed_dims=args.embed_dims,
        num_queries=args.num_queries,
        num_encoder_layers=2,
        num_decoder_layers=2,
        num_pseudo_tokens=3,
        topk=2,
        sp_thr=0.3,
        sp_iter_num=3,
    ).to(device)
    criterion = PFRPNLoss(weight_cls=1.0, weight_bbox=5.0, weight_iou=2.0, weight_ctr=5.0)

    # 可选加载已有权重（例如进行 selective_finetune 演示）
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"[Resume] Loaded pretrained weights from {args.resume}")

    # 3. 应用选择性冻结策略 & 构建分层学习率优化器
    trainable_cnt, total_cnt = apply_selective_finetune(model, mode=args.mode)
    print(f"[Params] Trainable: {trainable_cnt:,} / {total_cnt:,} ({100.0 * trainable_cnt / total_cnt:.1f}%)")

    param_groups = build_param_groups(model, base_lr=args.lr, weight_decay=1e-4)
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.05)

    # 4. 初始化 TensorBoard（未安装则优雅提示）
    writer = None
    if HAS_TENSORBOARD:
        tb_dir = out_dir / "tb_logs"
        writer = SummaryWriter(log_dir=str(tb_dir))
        print(f"[TensorBoard] Logging to {tb_dir} (launch via: tensorboard --logdir {tb_dir})")
    else:
        print("[TensorBoard] `tensorboard` package not installed in this env; skipping TB event files (Matplotlib PNGs will still be saved). Run `pip install tensorboard` to enable.")

    # 5. 训练迭代
    history: Dict[str, List[float]] = {
        "total_loss": [], "loss_cls": [], "loss_bbox": [], "loss_iou": [], "loss_ctr": [],
        "grad_norm": [], "lr": [], "val_ar10": [], "cross_ar10": [],
    }
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_metrics = {k: 0.0 for k in ["total_loss", "loss_cls", "loss_bbox", "loss_iou", "loss_ctr", "grad_norm"]}
        num_batches = 0

        for images, targets in train_loader:
            images = images.to(device)
            optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            total_loss, loss_dict = criterion(outputs, targets)
            total_loss.backward()

            # 官方核心稳定训练配置：clip_grad_norm_(max_norm=0.1)
            trainable_list = [p for p in model.parameters() if p.requires_grad]
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_list, max_norm=0.1).item())
            optimizer.step()

            ep_metrics["total_loss"] += float(total_loss.item())
            ep_metrics["loss_cls"] += float(loss_dict["loss_cls"].item())
            ep_metrics["loss_bbox"] += float(loss_dict["loss_bbox"].item())
            ep_metrics["loss_iou"] += float(loss_dict["loss_iou"].item())
            ep_metrics["loss_ctr"] += float(loss_dict["loss_ctr"].item())
            ep_metrics["grad_norm"] += grad_norm
            num_batches += 1
            global_step += 1

            if writer is not None:
                writer.add_scalar("train/total_loss", total_loss.item(), global_step)
                writer.add_scalar("train/loss_cls", loss_dict["loss_cls"].item(), global_step)
                writer.add_scalar("train/loss_bbox", loss_dict["loss_bbox"].item(), global_step)
                writer.add_scalar("train/loss_iou", loss_dict["loss_iou"].item(), global_step)
                writer.add_scalar("train/loss_ctr", loss_dict["loss_ctr"].item(), global_step)
                writer.add_scalar("train/grad_norm", grad_norm, global_step)

        scheduler.step()
        cur_lr = max(pg["lr"] for pg in optimizer.param_groups)

        for k in ep_metrics:
            ep_metrics[k] /= max(num_batches, 1)

        val_ar10 = evaluate_average_recall(model, val_loader, device, topk=10)
        cross_ar10 = evaluate_average_recall(model, cross_loader, device, topk=10)

        for k in ["total_loss", "loss_cls", "loss_bbox", "loss_iou", "loss_ctr", "grad_norm"]:
            history[k].append(ep_metrics[k])
        history["lr"].append(cur_lr)
        history["val_ar10"].append(val_ar10)
        history["cross_ar10"].append(cross_ar10)

        if writer is not None:
            writer.add_scalar("eval/val_AR10", val_ar10, epoch)
            writer.add_scalar("eval/cross_domain_AR10", cross_ar10, epoch)
            writer.add_scalar("train/lr", cur_lr, epoch)

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] "
            f"Loss: {ep_metrics['total_loss']:.3f} "
            f"(cls={ep_metrics['loss_cls']:.2f}, box={ep_metrics['loss_bbox']:.2f}, "
            f"iou={ep_metrics['loss_iou']:.2f}, ctr={ep_metrics['loss_ctr']:.2f}) | "
            f"GradNorm: {ep_metrics['grad_norm']:.2f} | "
            f"Val AR@10: {val_ar10:.1f}% | Cross AR@10: {cross_ar10:.1f}%"
        )

    # 6. 保存 Checkpoint 与 Matplotlib 可视化诊断图
    ckpt_path = out_dir / "pfrpn_latest.pth"
    torch.save({"model_state_dict": model.state_dict(), "args": vars(args)}, ckpt_path)
    plot_training_curves(history, out_dir / "training_curves.png")
    plot_predictions_and_internals(model, val_loader, device, out_dir / "predictions_and_csp.png")

    if writer is not None:
        writer.close()

    print(f"\n[Done] Checkpoint saved to: {ckpt_path}")
    print(f"[Done] Training curves saved to: {out_dir / 'training_curves.png'}")
    print(f"[Done] Predictions & CSP/SIA plot saved to: {out_dir / 'predictions_and_csp.png'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PF-RPN Minimal PyTorch Reproduction")
    parser.add_argument("--mode", type=str, default="full", choices=["full", "selective_finetune"])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--train-size", type=int, default=96)
    parser.add_argument("--val-size", type=int, default=24)
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--embed-dims", type=int, default=128)
    parser.add_argument("--num-queries", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--output-dir", type=str, default=str(Path(__file__).resolve().parent / "outputs"))
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
