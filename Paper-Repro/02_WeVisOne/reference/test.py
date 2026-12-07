"""
02_WeVisOne 极简复现 —— 独立推理测试、指标评估与测速脚本 (test.py)

对应论文：WeVisOne-VL: Unified Visual Perception from Objects to Pixels (arXiv:2610.31329)
对应章节：Section 5 (Experiments: §5.1.6 Referring Segmentation & §5.1.7 Promptable Matting)
参考官方源码：evaluation/metrics/refseg_metric.py & evaluation/metrics/matting_metric.py

评估内容（纯 NumPy / PyTorch 实现，无 OpenCV/MMDet 等重依赖）：
1. 加载 train.py 保存的 Checkpoint，严格区分 model.eval() 与 torch.no_grad()；
2. 分割指标：cIoU、mIoU、Pr@0.5（严格对齐 official refseg_metric.py）；
3. 抠图指标：MAD (×1000)、MSE (×1000)、SAD、Grad（纯 NumPy 有限差分梯度）；
4. 负样本拒答率：Negative Rejection Acc（正确输出 <NONE> 的比例）；
5. 消融对比表：Coarse (S/2) vs Aux (S/2) vs Cascade Final (S/1) 量化级联细化增益；
6. 单图端到端推理耗时与 FPS 测速（CUDA 下使用 torch.cuda.synchronize()）；
7. Matplotlib 自动绘制并保存测试集可视化对比图。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from dataset import UnifiedPerceptionTokenizer, WeVisOneToyDataset
from model import WeVisOneConfig, WeVisOneVL


# =============================================================================
# 1. 纯 NumPy 评测指标（对齐官方 refseg_metric.py & matting_metric.py）
# =============================================================================
def compute_binary_iou(pred_prob: np.ndarray, gt_mask: np.ndarray, thr: float = 0.5) -> Tuple[int, int, float]:
    """计算单张二值分割掩码的 (intersection, union, iou)。"""
    pred_bin = pred_prob >= thr
    gt_bin = gt_mask >= 0.5
    inter = int(np.logical_and(pred_bin, gt_bin).sum())
    union = int(np.logical_or(pred_bin, gt_bin).sum())
    if union == 0:
        return 0, 0, 1.0  # 官方 refseg_metric.py 约定：空目标对应空预测 IoU=1.0
    return inter, union, float(inter) / float(union)


def compute_matting_metrics_numpy(pred_alpha: np.ndarray, gt_alpha: np.ndarray) -> Dict[str, float]:
    """纯 NumPy 计算 Image Matting 核心指标（MAD×1000, MSE×1000, SAD, Grad）。"""
    pred = np.clip(pred_alpha.astype(np.float64), 0.0, 1.0)
    gt = np.clip(gt_alpha.astype(np.float64), 0.0, 1.0)
    diff = pred - gt
    abs_diff = np.abs(diff)

    # 纯 NumPy 空间一阶梯度幅值误差（对应官方 matting_metric.py 中的 Grad 指标思想）
    px, py = np.gradient(pred)
    gx, gy = np.gradient(gt)
    grad_err = float(np.square(np.hypot(px, py) - np.hypot(gx, gy)).sum() / 1000.0)

    return {
        "MAD": float(abs_diff.mean() * 1000.0),
        "MSE": float(np.square(diff).mean() * 1000.0),
        "SAD": float(abs_diff.sum() / 1000.0),
        "Grad": grad_err,
    }


@torch.no_grad()
def evaluate_model(
    model: WeVisOneVL,
    dataset: WeVisOneToyDataset,
    tokenizer: UnifiedPerceptionTokenizer,
    device: torch.device,
) -> Tuple[Dict[str, Dict[str, float]], List[Dict[str, object]]]:
    """在 eval_all 数据集上评估分割、抠图（含三尺度消融）与负样本拒答。"""
    model.eval()

    scales = ("mask_logits_coarse", "mask_logits_aux", "mask_logits")
    seg_stats = {k: {"inter": 0, "union": 0, "ious": []} for k in scales}
    mat_stats = {k: {"MAD": [], "MSE": [], "SAD": [], "Grad": []} for k in scales}
    neg_total, neg_correct = 0, 0
    vis_records: List[Dict[str, object]] = []

    for idx in range(len(dataset)):
        sample = dataset[idx]
        img = sample["image"].to(device)  # [3, S, S]
        input_ids = sample["input_ids"]
        colon_idx = input_ids.tolist().index(tokenizer.colon_id)
        prompt_ids = input_ids[: colon_idx + 1]  # 截断到冒号，测试真实自回归生成

        if sample["is_negative"]:
            neg_total += 1
            gen = model.generate_and_decode(img, prompt_ids, tokenizer, max_new_tokens=10)
            if gen["is_none"]:
                neg_correct += 1
            continue

        # 使用 Teacher-Forcing 下的 <OBJ> 隐藏态 + GT 框评估像素解码器三尺度精度（控制变量做干净消融）
        pos = sample["obj_positions"].to(device)
        boxes = sample["obj_boxes"].to(device)
        gt_masks = sample["obj_masks"].numpy()  # [Q, S, S]
        out = model(
            images=img.unsqueeze(0),
            input_ids=input_ids.unsqueeze(0).to(device),
            attention_mask=torch.ones((1, len(input_ids)), device=device, dtype=torch.long),
            obj_positions=[pos],
            obj_boxes=[boxes],
            run_mask_decoder=True,
        )
        dec = out["decoder_outputs"][0]
        assert dec is not None

        for key in scales:
            logits = dec[key]  # [Q, H_k, W_k]
            if logits.shape[-2:] != gt_masks.shape[-2:]:
                logits = F.interpolate(
                    logits[:, None], size=gt_masks.shape[-2:], mode="bilinear", align_corners=False
                )[:, 0]
            probs = logits.sigmoid().cpu().numpy()  # [Q, S, S]

            for q in range(probs.shape[0]):
                if sample["task"] == "seg":
                    inter, union, iou = compute_binary_iou(probs[q], gt_masks[q])
                    seg_stats[key]["inter"] += inter
                    seg_stats[key]["union"] += union
                    seg_stats[key]["ious"].append(iou)
                elif sample["task"] == "mat":
                    m = compute_matting_metrics_numpy(probs[q], gt_masks[q])
                    for mk, mv in m.items():
                        mat_stats[key][mk].append(mv)

        if len(vis_records) < 4:
            coarse_up = F.interpolate(
                dec["mask_logits_coarse"][:1, None],
                size=gt_masks.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )[0, 0].sigmoid().cpu().numpy()
            final_pred = dec["mask_logits"][0].sigmoid().cpu().numpy()
            vis_records.append(
                {
                    "task": sample["task"],
                    "cls": sample["query_class"],
                    "image": sample["image"].permute(1, 2, 0).numpy(),
                    "box": sample["obj_boxes"][0].numpy() * model.cfg.image_size,
                    "gt": gt_masks[0],
                    "coarse": coarse_up,
                    "final": final_pred,
                }
            )

    summary: Dict[str, Dict[str, float]] = {}
    for key in scales:
        s = seg_stats[key]
        ious = s["ious"]
        m = mat_stats[key]
        summary[key] = {
            "cIoU": 100.0 * s["inter"] / max(s["union"], 1),
            "mIoU": 100.0 * float(np.mean(ious)) if ious else 0.0,
            "Pr@0.5": 100.0 * float(np.mean([x >= 0.5 for x in ious])) if ious else 0.0,
            "MAD(x1e3)": float(np.mean(m["MAD"])) if m["MAD"] else 0.0,
            "MSE(x1e3)": float(np.mean(m["MSE"])) if m["MSE"] else 0.0,
            "SAD": float(np.mean(m["SAD"])) if m["SAD"] else 0.0,
            "Grad": float(np.mean(m["Grad"])) if m["Grad"] else 0.0,
        }
    summary["rejection"] = {
        "Reject_Acc": 100.0 * neg_correct / max(neg_total, 1),
        "Num_Neg": float(neg_total),
    }
    return summary, vis_records


@torch.no_grad()
def benchmark_latency(
    model: WeVisOneVL,
    sample: Dict[str, object],
    device: torch.device,
    warmup: int = 5,
    iters: int = 30,
) -> Tuple[float, float]:
    """带 torch.cuda.synchronize() 的单图前向+像素解码测速。"""
    model.eval()
    img = sample["image"].unsqueeze(0).to(device)
    ids = sample["input_ids"].unsqueeze(0).to(device)
    attn = torch.ones_like(ids)
    pos = [sample["obj_positions"].to(device)]
    boxes = [sample["obj_boxes"].to(device)]

    for _ in range(warmup):
        _ = model(img, ids, attn, obj_positions=pos, obj_boxes=boxes, run_mask_decoder=True)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(img, ids, attn, obj_positions=pos, obj_boxes=boxes, run_mask_decoder=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    avg_ms = (elapsed / iters) * 1000.0
    fps = 1000.0 / max(avg_ms, 1e-6)
    return avg_ms, fps


def save_test_visualizations(
    vis_records: List[Dict[str, object]],
    summary: Dict[str, Dict[str, float]],
    out_path: Path,
) -> None:
    """绘制测试集预测对比图（Input | GT | Coarse S/2 | Final S/1 | Abs Error）。"""
    n = len(vis_records)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 5, figsize=(13, 2.8 * n), squeeze=False)
    col_titles = ["Input + Box", "GT Mask/Alpha", "Coarse (S/2)", "Final Cascade (S/1)", "|Final - GT| Error"]

    for r, rec in enumerate(vis_records):
        axes[r, 0].imshow(np.clip(rec["image"], 0, 1))
        box = rec["box"]
        axes[r, 0].add_patch(
            plt.Rectangle(
                (box[0], box[1]), box[2] - box[0], box[3] - box[1],
                fill=False, edgecolor="yellow", linewidth=1.6,
            )
        )
        axes[r, 0].set_ylabel(f"{rec['task']} ({rec['cls']})", fontsize=9)
        axes[r, 1].imshow(rec["gt"], cmap="gray", vmin=0, vmax=1)
        axes[r, 2].imshow(rec["coarse"], cmap="gray", vmin=0, vmax=1)
        axes[r, 3].imshow(rec["final"], cmap="gray", vmin=0, vmax=1)
        axes[r, 4].imshow(np.abs(rec["final"] - rec["gt"]), cmap="magma", vmin=0, vmax=0.5)
        for c in range(5):
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=10)
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    final_m = summary["mask_logits"]
    fig.suptitle(
        f"WeVisOne-VL Test Results | Seg mIoU={final_m['mIoU']:.1f}% | "
        f"Matting MAD={final_m['MAD(x1e3)']:.1f} | Reject Acc={summary['rejection']['Reject_Acc']:.1f}%",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="WeVisOne-VL Minimal Evaluation & Benchmark")
    parser.add_argument(
        "--ckpt",
        type=str,
        default=str(Path(__file__).parent / "outputs" / "wevisone_ckpt.pt"),
    )
    parser.add_argument("--num_samples", type=int, default=36)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Run train.py first.")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = WeVisOneConfig(**ckpt["cfg"])
    tokenizer = UnifiedPerceptionTokenizer()
    model = WeVisOneVL(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    eval_ds = WeVisOneToyDataset(
        num_samples=args.num_samples,
        image_size=cfg.image_size,
        patch_size=cfg.patch_size,
        spatial_merge_size=cfg.spatial_merge_size,
        mode="eval_all",
        seed=args.seed,
        tokenizer=tokenizer,
    )

    summary, vis_records = evaluate_model(model, eval_ds, tokenizer, device)

    print("\n================ WeVisOne-VL Evaluation & Multi-Scale Ablation ================")
    header = f"{'Decoder Head':20s} | {'cIoU%':>6s} | {'mIoU%':>6s} | {'Pr@0.5':>6s} | {'MAD(1e3)':>8s} | {'MSE(1e3)':>8s} | {'SAD':>6s} | {'Grad':>6s}"
    print(header)
    print("-" * len(header))
    for key, label in [
        ("mask_logits_coarse", "Coarse (S/2)"),
        ("mask_logits_aux", "Cascade Aux (S/2)"),
        ("mask_logits", "Cascade Final (S/1)"),
    ]:
        m = summary[key]
        print(
            f"{label:20s} | {m['cIoU']:6.2f} | {m['mIoU']:6.2f} | {m['Pr@0.5']:6.2f} | "
            f"{m['MAD(x1e3)']:8.2f} | {m['MSE(x1e3)']:8.2f} | {m['SAD']:6.3f} | {m['Grad']:6.3f}"
        )
    print("-" * len(header))
    print(
        f"Negative Rejection Acc: {summary['rejection']['Reject_Acc']:.2f}% "
        f"(over {int(summary['rejection']['Num_Neg'])} absent-target queries)"
    )

    # 选一条含像素目标的样本做单图测速
    bench_sample = next(s for s in eval_ds if s["obj_positions"] is not None)
    avg_ms, fps = benchmark_latency(model, bench_sample, device)
    print(f"Single-Image Latency ({device}): {avg_ms:.2f} ms | Throughput: {fps:.1f} FPS")

    out_plot = ckpt_path.parent / "test_predictions.png"
    save_test_visualizations(vis_records, summary, out_plot)
    print(f"[Done] Test visualization saved to: {out_plot}")


if __name__ == "__main__":
    main()
