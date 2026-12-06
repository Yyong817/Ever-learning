"""
PF-RPN 极简复现 - 独立推理测试与多维度指标评估脚本 (test.py)
============================================================
与 train.py 构成完整训练-测试工程闭环，重点掌握以下实战技能：
1. 标准推理范式：加载 Checkpoint + `model.eval()` + `with torch.no_grad():`
   （注释讲透为什么 `eval()` 和 `no_grad()` 缺一不可）。
2. 纯 NumPy 实现 PF-RPN 论文完整评测协议（对应官方 README 主表指标）：
   - 多 Top-K 召回率：AR@5 / AR@10 / AR@30（IoU 0.50:0.05:0.95 平均，对应官方 AR100/AR300/AR900）
   - 分阈值召回率：AR_50 / AR_75
   - 分尺度召回率：AR_s (小目标) / AR_m (中目标) / AR_l (大目标)
3. 推理后处理消融对比：一键对比 `cls`（仅分类分）、`both`（PF-RPN 默认 `cls + centerness`）、
   `fuse`（几何加权 `cls^0.4 * ctr^0.6`）三种打分策略在源域与未见跨域上的表现。
4. 真实 GPU/CPU 推理测速：演示 warmup + `torch.cuda.synchronize()` 精确测量单图延迟 (ms) 与 FPS。
5. Matplotlib 自动生成测试报告图 `outputs/test_eval_report.png`：
   - 上排：源域 2 张 + 未见跨域 2 张测试图的预测框 vs GT 框（标出每个 GT 是否被成功召回及最大 IoU）；
   - 下排：Recall vs IoU 阈值曲线（对比源域/跨域 & `cls` vs `both` 打分策略）。

运行示例：
  python test.py --checkpoint outputs/pfrpn_latest.pth
"""

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import build_dataloaders, cxcywh_norm_to_xyxy_pixel
from model import PFRPN


# ==============================================================================
# 1. 纯 NumPy 评测工具：IoU 矩阵 + 完整 PF-RPN AR 指标簇
# ==============================================================================
def compute_iou_matrix_np(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """向量化计算两组 xyxy 像素框之间的两两 IoU 矩阵。

    Args:
        boxes1: [N, 4] (x1, y1, x2, y2) 预测框
        boxes2: [M, 4] (x1, y1, x2, y2) GT 框
    Returns:
        iou:    [N, M] ∈ [0, 1]
    """
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)

    # 利用 NumPy 广播机制: [N, 1, 2] 与 [1, M, 2] -> [N, M, 2]
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)                                  # [N, M, 2]
    inter = wh[:, :, 0] * wh[:, :, 1]                              # [N, M]

    area1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])  # [N]
    area2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])  # [M]
    union = area1[:, None] + area2[None, :] - inter + 1e-6         # [N, M]
    return inter / union


@torch.no_grad()
def evaluate_pfrpn_suite(
    model: PFRPN,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    score_mode: str = "both",
    topk_list: Tuple[int, ...] = (5, 10, 30),
) -> Dict[str, Any]:
    """计算 PF-RPN 完整评测指标（完全纯 NumPy 统计，不依赖 pycocotools）：
    - AR@k (k in topk_list): IoU ∈ [0.50, 0.55, ..., 0.95] 的平均召回率 (%)
    - AR50 / AR75 (基于 AR@10): 单阈值召回率 (%)
    - AR_s / AR_m / AR_l (基于 AR@10): 按 GT 像素面积占比划分为小/中/大目标的分尺度 AR (%)
    - recall_curve: 在 10 个 IoU 阈值上对应的逐阈值召回率数组 [10]，用于 Matplotlib 绘图
    """
    # 推理铁律 1：必须调用 model.eval() 关闭 Dropout / 固定 BatchNorm 统计量
    # 推理铁律 2：配合 @torch.no_grad() 禁用计算图构建，省显存且提速 2~3 倍
    model.eval()
    iou_thresholds = np.linspace(0.50, 0.95, 10)  # [10]: 0.50, 0.55, ..., 0.95

    # 收集每个 GT 在不同 topk 下的最大匹配 IoU，以及每个 GT 的面积占比（用于分尺度统计）
    max_ious_by_k: Dict[int, List[np.ndarray]] = {k: [] for k in topk_list}
    gt_area_ratios: List[np.ndarray] = []

    for images, targets in dataloader:
        images = images.to(device)
        preds = model.predict(images, score_mode=score_mode)

        for pred, tgt in zip(preds, targets):
            H, W = tgt["img_size"]
            gt_xyxy = tgt["boxes_xyxy"].numpy()  # [M, 4]
            if len(gt_xyxy) == 0:
                continue

            # 计算每个 GT 框占整图面积的比例，模拟 COCO 的 small / medium / large 尺度划分
            gt_areas = np.maximum(0.0, gt_xyxy[:, 2] - gt_xyxy[:, 0]) * np.maximum(0.0, gt_xyxy[:, 3] - gt_xyxy[:, 1])
            gt_area_ratios.append(gt_areas / float(H * W))

            all_pred_xyxy = cxcywh_norm_to_xyxy_pixel(pred["boxes"].cpu().numpy(), img_w=W, img_h=H)  # [Q, 4]
            for k in topk_list:
                k_eff = min(k, len(all_pred_xyxy))
                if k_eff == 0:
                    max_ious_by_k[k].append(np.zeros((len(gt_xyxy),), dtype=np.float32))
                else:
                    iou_mat = compute_iou_matrix_np(all_pred_xyxy[:k_eff], gt_xyxy)  # [k_eff, M]
                    max_ious_by_k[k].append(iou_mat.max(axis=0))                     # [M]

    if len(gt_area_ratios) == 0:
        return {"total_gt": 0}

    all_area_ratios = np.concatenate(gt_area_ratios, axis=0)  # [Total_GT]
    metrics: Dict[str, Any] = {
        "total_gt": int(len(all_area_ratios)),
        "iou_thresholds": iou_thresholds,
    }

    # 1. 计算不同 Top-K 的 AR@K
    for k in topk_list:
        max_ious = np.concatenate(max_ious_by_k[k], axis=0)  # [Total_GT]
        # 广播比较: [Total_GT, 1] >= [1, 10] -> [Total_GT, 10] -> 按 GT 维求均值 -> [10]
        recalls_per_thr = (max_ious[:, None] >= iou_thresholds[None, :]).mean(axis=0) * 100.0
        metrics[f"AR@{k}"] = float(recalls_per_thr.mean())

        # 以中间档 topk=10 作为基准，输出 AR50 / AR75 / 曲线 与 分尺度 ARs/ARm/ARl
        if k == 10:
            metrics["AR50"] = float(recalls_per_thr[0])   # IoU = 0.50
            metrics["AR75"] = float(recalls_per_thr[5])   # IoU = 0.75
            metrics["recall_curve"] = recalls_per_thr     # [10]

            # 按面积占比 3 分位（<4% 小目标, 4%~8% 中目标, >=8% 大目标）统计分尺度 AR
            small_mask = all_area_ratios < 0.04
            med_mask = (all_area_ratios >= 0.04) & (all_area_ratios < 0.08)
            large_mask = all_area_ratios >= 0.08

            for scale_name, mask in [("AR_s", small_mask), ("AR_m", med_mask), ("AR_l", large_mask)]:
                if mask.any():
                    scale_rec = (max_ious[mask, None] >= iou_thresholds[None, :]).mean() * 100.0
                    metrics[scale_name] = float(scale_rec)
                else:
                    metrics[scale_name] = float("nan")

    return metrics


# ==============================================================================
# 2. 精确推理耗时与 FPS 测速（含 CUDA 同步关键细节！）
# ==============================================================================
@torch.no_grad()
def benchmark_inference_speed(
    model: PFRPN,
    device: torch.device,
    img_size: int = 128,
    warmup_iters: int = 5,
    bench_iters: int = 20,
) -> Tuple[float, float]:
    """测量单张图像 (B=1) 的平均前向推理耗时 (ms/img) 与吞吐量 (FPS)。

    新手极易踩坑点：
    - PyTorch 的 CUDA 核函数是**异步发射**的！如果不加 `torch.cuda.synchronize()`，
      `time.perf_counter()` 测到的只是 CPU 发射指令的时间，会虚快几倍甚至几十倍！
    """
    model.eval()
    dummy_img = torch.randn(1, 3, img_size, img_size, device=device)

    # Warmup：让 CUDA kernel 编译缓存、显存分配器预热稳定
    for _ in range(warmup_iters):
        _ = model.predict(dummy_img, score_mode="both")
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(bench_iters):
        _ = model.predict(dummy_img, score_mode="both")
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - t0

    avg_ms = (elapsed_sec / bench_iters) * 1000.0
    fps = bench_iters / max(elapsed_sec, 1e-9)
    return avg_ms, fps


# ==============================================================================
# 3. Matplotlib 测试诊断报告图（预测案例画廊 + Recall-vs-IoU 曲线）
# ==============================================================================
@torch.no_grad()
def plot_test_report(
    model: PFRPN,
    val_loader: torch.utils.data.DataLoader,
    cross_loader: torch.utils.data.DataLoader,
    curves_dict: Dict[str, Tuple[np.ndarray, np.ndarray]],
    device: torch.device,
    save_path: Path,
    top_vis: int = 5,
) -> None:
    """绘制 2 行测试报告：
    - 第 1 行 (4 列)：2 张源域测试图 + 2 张未见跨域测试图（绿虚线 GT + 红实线 Top 预测 + 每个 GT 的最大 IoU）。
    - 第 2 行 (整行宽图)：Recall@10 vs IoU 阈值曲线，直观对比源域/跨域以及 cls vs both 打分策略。
    """
    model.eval()
    src_imgs, src_tgts = next(iter(val_loader))
    crs_imgs, crs_tgts = next(iter(cross_loader))

    vis_items = [
        ("Source Test #1", src_imgs[0:1], src_tgts[0]),
        ("Source Test #2", src_imgs[1:2], src_tgts[1]),
        ("Cross-Domain #1 (Zero-Shot)", crs_imgs[0:1], crs_tgts[0]),
        ("Cross-Domain #2 (Zero-Shot)", crs_imgs[1:2], crs_tgts[1]),
    ]

    fig = plt.figure(figsize=(16, 8.2), dpi=130)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.32, wspace=0.18)
    fig.suptitle("PF-RPN Evaluation Report: Qualitative Proposals & Recall-IoU Curves", fontsize=14, fontweight="bold")

    # 第 1 行：4 张测试样图
    for col, (title, img_batch, tgt) in enumerate(vis_items):
        ax = fig.add_subplot(gs[0, col])
        pred = model.predict(img_batch.to(device), score_mode="both")[0]

        H, W = tgt["img_size"]
        img_np = tgt["raw_image"].permute(1, 2, 0).numpy()
        gt_xyxy = tgt["boxes_xyxy"].numpy()
        pred_xyxy = cxcywh_norm_to_xyxy_pixel(pred["boxes"][:top_vis].cpu().numpy(), img_w=W, img_h=H)

        iou_mat = compute_iou_matrix_np(pred_xyxy, gt_xyxy)  # [top_vis, M]
        gt_best_iou = iou_mat.max(axis=0) if len(gt_xyxy) > 0 else np.array([])

        ax.imshow(img_np)
        for i, (x1, y1, x2, y2) in enumerate(gt_xyxy):
            hit = gt_best_iou[i] >= 0.50
            edge_c = "#00ff00" if hit else "#ffff00"
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2.0, edgecolor=edge_c, facecolor="none", linestyle="--")
            ax.add_patch(rect)
            ax.text(
                x1, min(H - 4, y2 - 2), f"IoU:{gt_best_iou[i]:.2f}",
                color="black", fontsize=7, bbox=dict(facecolor=edge_c, alpha=0.8, pad=1, edgecolor="none")
            )
        for (x1, y1, x2, y2) in pred_xyxy:
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.4, edgecolor="#ff3333", facecolor="none", alpha=0.85)
            ax.add_patch(rect)

        ax.set_title(title, fontsize=10)
        ax.axis("off")

    # 第 2 行：Recall vs IoU 阈值对比曲线
    ax_curve = fig.add_subplot(gs[1, :])
    styles = [
        ("Source | both (cls+ctr)", "-", "o", "#1f77b4"),
        ("Source | cls only", "--", "s", "#ff7f0e"),
        ("Cross-Domain | both (cls+ctr)", "-", "^", "#2ca02c"),
        ("Cross-Domain | cls only", "--", "d", "#9467bd"),
    ]
    for label, ls, mk, color in styles:
        if label in curves_dict:
            thrs, recs = curves_dict[label]
            ax_curve.plot(thrs, recs, linestyle=ls, marker=mk, color=color, linewidth=2.0, label=label)

    ax_curve.set_title("Recall@10 vs. IoU Threshold (Prompt-Free Evaluation)", fontsize=11)
    ax_curve.set_xlabel("IoU Threshold")
    ax_curve.set_ylabel("Recall@10 (%)")
    ax_curve.set_xlim(0.48, 0.97)
    ax_curve.set_ylim(-2, 105)
    ax_curve.grid(True, linestyle="--", alpha=0.45)
    ax_curve.legend(loc="upper right", ncol=2, fontsize=9)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# 4. 评测主入口
# ==============================================================================
def format_metric_row(name: str, m: Dict[str, Any]) -> str:
    return (
        f"| {name:<28} | {m['AR@5']:6.1f} | {m['AR@10']:6.1f} | {m['AR@30']:6.1f} "
        f"| {m['AR50']:6.1f} | {m['AR75']:6.1f} | {m['AR_s']:6.1f} | {m['AR_m']:6.1f} | {m['AR_l']:6.1f} |"
    )


def run_test(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    ckpt_path = Path(args.checkpoint)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 构建测试集（源域验证集 + 未见跨域测试集）
    _, val_loader, cross_loader = build_dataloaders(
        train_size=32,
        val_size=args.val_size,
        img_size=args.img_size,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    # 2. 初始化模型并加载训练保存的 Checkpoint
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

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"[Test] Loaded checkpoint: {ckpt_path}")
    else:
        print(f"[Warning] Checkpoint not found at {ckpt_path}; evaluating randomly initialized weights!")

    # 3. 对比 3 种后处理打分策略在源域 & 未见跨域上的完整指标
    print("\n================ PF-RPN Evaluation Table (Prompt-Free AR, %) ================")
    header = "| Split & Score Mode           |  AR@5  | AR@10  | AR@30  |  AR50  |  AR75  |  AR_s  |  AR_m  |  AR_l  |"
    sep =    "|------------------------------|--------|--------|--------|--------|--------|--------|--------|--------|"
    print(header)
    print(sep)

    curves_dict: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for split_name, loader in [("Source", val_loader), ("Cross-Domain", cross_loader)]:
        for mode in ("cls", "both", "fuse"):
            m = evaluate_pfrpn_suite(model, loader, device, score_mode=mode)
            tag = f"{split_name} | {mode}"
            print(format_metric_row(tag, m))
            if mode == "both":
                curves_dict[f"{split_name} | both (cls+ctr)"] = (m["iou_thresholds"], m["recall_curve"])
            elif mode == "cls":
                curves_dict[f"{split_name} | cls only"] = (m["iou_thresholds"], m["recall_curve"])

    # 4. 测速（含 CUDA 同步）
    avg_ms, fps = benchmark_inference_speed(model, device=device, img_size=args.img_size)
    print(f"\n[Speed] Device={device} | Latency: {avg_ms:.2f} ms/img | Throughput: {fps:.1f} FPS")

    # 5. 保存 Matplotlib 可视化测试报告图
    report_path = out_dir / "test_eval_report.png"
    plot_test_report(model, val_loader, cross_loader, curves_dict, device, report_path)
    print(f"[Done] Test evaluation report saved to: {report_path}")


def parse_args() -> argparse.Namespace:
    default_dir = Path(__file__).resolve().parent / "outputs"
    parser = argparse.ArgumentParser(description="PF-RPN Evaluation & Inference Test Script")
    parser.add_argument("--checkpoint", type=str, default=str(default_dir / "pfrpn_latest.pth"))
    parser.add_argument("--output-dir", type=str, default=str(default_dir))
    parser.add_argument("--val-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--embed-dims", type=int, default=128)
    parser.add_argument("--num-queries", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_test(parse_args())
