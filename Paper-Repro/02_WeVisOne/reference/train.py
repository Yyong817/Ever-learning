"""
02_WeVisOne 极简复现 —— 三阶段课程 SFT 与抠图微调主流程 (train.py)

对应论文：WeVisOne-VL: Unified Visual Perception from Objects to Pixels (arXiv:2610.31329)
对应章节：Section 4.1 (Curriculum SFT) & Appendix B (Implementation Details)
参考官方源码：training/sft/trainer.py & training/sft/train.py

完整演示 WeVisOne-VL 最核心的微调工程设计（拒绝 HuggingFace Trainer 黑盒）：
1. 模块级差异化学习率（Per-Module LR）：
   - SFT-S3 联合训练：LLM / Vision / Merger / MaskDecoder 独立设置 LR（对齐 trainer.py）；
   - Matting 微调：冻结 VLM，MaskDecoder 主干用 1× LR，highres_refine 级联头用 5× LR（对齐 Appendix B.2）；
2. Weight Decay 精确过滤：bias、LayerNorm、GroupNorm 不施加权重衰减；
3. Warmup + Cosine 学习率调度 + 梯度裁剪（clip_grad_norm_）；
4. 全程集成 TensorBoard（Loss、各模块 LR、Grad Norm）与 Matplotlib 训练曲线+预测对比图。
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from dataset import UnifiedPerceptionTokenizer, WeVisOneToyDataset, wevisone_collate_fn
from loss import compute_joint_sft_loss
from model import WeVisOneConfig, WeVisOneVL


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _is_no_decay(param_name: str, param: torch.Tensor) -> bool:
    """bias、1D 归一化参数（LayerNorm / GroupNorm）与 embedding 不加 weight decay。"""
    if param.ndim < 2 or param_name.endswith(".bias"):
        return True
    no_decay_keys = ("norm", "embed", "level_embed", "pos_embed")
    return any(k in param_name.lower() for k in no_decay_keys)


def build_stage_optimizer(
    model: WeVisOneVL,
    stage: str,
    base_lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """构造按模块分组的 AdamW 优化器（严格复现官方 trainer.py 与 Appendix B.2）。

    不同模块的 LR 比例对齐原论文 Table 11 & Appendix B.2：
    - sft_s1:       仅 LLM 可训，LR = base_lr
    - sft_s3_joint: llm = 1.0x, vision = 0.5x, merger = 1.0x, mask_decoder = 2.0x
    - matting_ft:   VLM 冻结；decoder_base = 1.0x, highres_refine = 5.0x（Paper: 5e-7 vs 2.5e-6）
    """
    groups: Dict[Tuple[str, bool], List[torch.Tensor]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if stage == "matting_ft":
            mod = "refine" if "highres_refine" in name else "decoder_base"
        else:
            if name.startswith("mask_decoder."):
                mod = "mask_decoder"
            elif "vision.merger" in name:
                mod = "merger"
            elif name.startswith("vision."):
                mod = "vision"
            else:
                mod = "llm"
        decay = not _is_no_decay(name, param)
        groups.setdefault((mod, decay), []).append(param)

    lr_scale = {
        "llm": 1.0,
        "vision": 0.5,
        "merger": 1.0,
        "mask_decoder": 2.0,
        "decoder_base": 1.0,
        "refine": 5.0,
    }

    param_groups = []
    for (mod, decay), params in groups.items():
        param_groups.append(
            {
                "name": f"{mod}_{'wd' if decay else 'nowd'}",
                "params": params,
                "lr": base_lr * lr_scale.get(mod, 1.0),
                "weight_decay": weight_decay if decay else 0.0,
            }
        )
    return torch.optim.AdamW(param_groups)


def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float = 0.1
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def run_curriculum_stage(
    model: WeVisOneVL,
    tokenizer: UnifiedPerceptionTokenizer,
    stage: str,
    steps: int,
    batch_size: int,
    base_lr: float,
    weight_decay: float,
    grad_clip: float,
    device: torch.device,
    writer: SummaryWriter,
    global_step_offset: int,
    seed: int,
) -> Tuple[int, Dict[str, List[float]]]:
    """执行单个课程微调阶段，返回更新后的 global_step 与日志曲线。"""
    model.configure_trainable_stage(stage)
    model.train()

    trainable_cnt = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_cnt = sum(p.numel() for p in model.parameters())
    print(
        f"\n[Stage: {stage}] trainable={trainable_cnt:,}/{total_cnt:,} "
        f"({100.0 * trainable_cnt / total_cnt:.1f}%), steps={steps}, base_lr={base_lr:.1e}"
    )

    dataset = WeVisOneToyDataset(
        num_samples=max(64, steps * batch_size),
        image_size=model.cfg.image_size,
        patch_size=model.cfg.patch_size,
        spatial_merge_size=model.cfg.spatial_merge_size,
        mode=stage,
        seed=seed,
        tokenizer=tokenizer,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: wevisone_collate_fn(b, pad_id=tokenizer.pad_id),
    )

    optimizer = build_stage_optimizer(model, stage, base_lr=base_lr, weight_decay=weight_decay)
    scheduler = build_cosine_scheduler(optimizer, total_steps=steps, warmup_ratio=0.1)

    history: Dict[str, List[float]] = {"total": [], "text": [], "mask": [], "grad_norm": []}
    data_iter = iter(loader)

    for local_step in range(1, steps + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        images = batch["images"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        obj_positions = [p.to(device) if p is not None else None for p in batch["obj_positions"]]
        obj_boxes = [b.to(device) if b is not None else None for b in batch["obj_boxes"]]
        obj_masks = [m.to(device) if m is not None else None for m in batch["obj_masks"]]

        optimizer.zero_grad(set_to_none=True)
        outputs = model(
            images=images,
            input_ids=input_ids,
            attention_mask=attention_mask,
            obj_positions=obj_positions,
            obj_boxes=obj_boxes,
            run_mask_decoder=(stage != "sft_s1"),
        )
        loss_dict = compute_joint_sft_loss(
            model=model,
            outputs=outputs,
            labels=labels,
            obj_masks=obj_masks,
            stage=stage,
            mask_loss_weight=10.0,
        )

        loss_dict["loss"].backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=grad_clip
            )
        )
        optimizer.step()
        scheduler.step()

        gstep = global_step_offset + local_step
        l_tot = float(loss_dict["loss"].detach())
        l_txt = float(loss_dict["loss_text"])
        l_msk = float(loss_dict["loss_mask"])
        history["total"].append(l_tot)
        history["text"].append(l_txt)
        history["mask"].append(l_msk)
        history["grad_norm"].append(grad_norm)

        writer.add_scalar(f"{stage}/loss_total", l_tot, gstep)
        writer.add_scalar(f"{stage}/loss_text", l_txt, gstep)
        writer.add_scalar(f"{stage}/loss_mask", l_msk, gstep)
        writer.add_scalar(f"{stage}/grad_norm", grad_norm, gstep)
        writer.add_scalar(f"{stage}/lr_group0", optimizer.param_groups[0]["lr"], gstep)

        if local_step == 1 or local_step % max(1, steps // 4) == 0 or local_step == steps:
            print(
                f"  step {local_step:3d}/{steps} | total={l_tot:.4f} "
                f"text={l_txt:.4f} pixel={l_msk:.4f} | grad_norm={grad_norm:.2f} "
                f"| lr0={optimizer.param_groups[0]['lr']:.2e}"
            )

    return global_step_offset + steps, history


@torch.no_grad()
def save_training_visualizations(
    model: WeVisOneVL,
    tokenizer: UnifiedPerceptionTokenizer,
    stage_histories: Dict[str, Dict[str, List[float]]],
    out_dir: Path,
    device: torch.device,
) -> None:
    """绘制并保存两张核心可视化图：多阶段训练曲线 + 分割/抠图中间结果对比图。"""
    # 1) 多阶段 Loss 与 Grad Norm 曲线
    num_stages = len(stage_histories)
    fig, axes = plt.subplots(1, num_stages, figsize=(5 * num_stages, 3.8), squeeze=False)
    for idx, (stage_name, hist) in enumerate(stage_histories.items()):
        ax = axes[0, idx]
        steps_x = np.arange(1, len(hist["total"]) + 1)
        ax.plot(steps_x, hist["total"], label="total_loss", linewidth=2.0)
        if any(v > 0 for v in hist["text"]):
            ax.plot(steps_x, hist["text"], label="ntp_loss", linestyle="--")
        if any(v > 0 for v in hist["mask"]):
            ax.plot(steps_x, hist["mask"], label="pixel_loss", linestyle=":")
        ax.set_title(f"Stage: {stage_name}")
        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "train_curves.png", dpi=150)
    plt.close(fig)

    # 2) 像素解码器多尺度预测可视化（Input RGB | GT Alpha | Coarse S/2 | Final S/1）
    model.eval()
    vis_ds = WeVisOneToyDataset(
        num_samples=4,
        image_size=model.cfg.image_size,
        patch_size=model.cfg.patch_size,
        spatial_merge_size=model.cfg.spatial_merge_size,
        mode="matting_ft",
        seed=999,
        tokenizer=tokenizer,
    )
    batch = wevisone_collate_fn([vis_ds[0], vis_ds[1]], pad_id=tokenizer.pad_id)
    outputs = model(
        images=batch["images"].to(device),
        input_ids=batch["input_ids"].to(device),
        attention_mask=batch["attention_mask"].to(device),
        obj_positions=[p.to(device) if p is not None else None for p in batch["obj_positions"]],
        obj_boxes=[b.to(device) if b is not None else None for b in batch["obj_boxes"]],
        run_mask_decoder=True,
    )

    fig, axes = plt.subplots(2, 4, figsize=(11, 5.5))
    titles = ["Input RGB + Box", "GT Alpha Matte", "Coarse Pred (S/2)", "Cascade Final (S/1)"]
    for row in range(2):
        img_np = batch["images"][row].permute(1, 2, 0).numpy()
        gt_np = batch["obj_masks"][row][0].numpy()
        dec = outputs["decoder_outputs"][row]
        coarse_np = dec["mask_logits_coarse"][0].sigmoid().cpu().numpy()
        final_np = dec["mask_logits"][0].sigmoid().cpu().numpy()
        box = batch["obj_boxes"][row][0].numpy() * model.cfg.image_size

        axes[row, 0].imshow(np.clip(img_np, 0, 1))
        rect = plt.Rectangle(
            (box[0], box[1]), box[2] - box[0], box[3] - box[1],
            fill=False, edgecolor="yellow", linewidth=1.8,
        )
        axes[row, 0].add_patch(rect)
        axes[row, 1].imshow(gt_np, cmap="gray", vmin=0, vmax=1)
        axes[row, 2].imshow(coarse_np, cmap="gray", vmin=0, vmax=1)
        axes[row, 3].imshow(final_np, cmap="gray", vmin=0, vmax=1)
        for col in range(4):
            if row == 0:
                axes[row, col].set_title(titles[col], fontsize=10)
            axes[row, col].axis("off")

    plt.tight_layout()
    plt.savefig(out_dir / "train_pixel_preview.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="WeVisOne-VL Minimal Curriculum SFT & Matting FT")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["sft_s1", "sft_s3_joint", "matting_ft", "all"],
        help="要运行的课程阶段（all 表示依次跑完 S1 -> S3 Joint -> Matting FT）",
    )
    parser.add_argument("--steps", type=int, default=20, help="每个阶段的训练步数")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-3, help="Toy 模型基础学习率")
    parser.add_argument("--use_lora", action="store_true", help="在 SFT-S3 中对 LLM 启用 LoRA")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default=str(Path(__file__).parent / "outputs"))
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(out_dir / "tb_logs"))

    tokenizer = UnifiedPerceptionTokenizer()
    cfg = WeVisOneConfig(
        vocab_size=tokenizer.vocab_size,
        img_token_id=tokenizer.img_id,
        obj_token_id=tokenizer.obj_id,
        use_lora=args.use_lora,
    )
    model = WeVisOneVL(cfg).to(device)
    print(f"Device: {device} | Total params: {sum(p.numel() for p in model.parameters()):,}")

    stages = ["sft_s1", "sft_s3_joint", "matting_ft"] if args.stage == "all" else [args.stage]
    gstep = 0
    histories: Dict[str, Dict[str, List[float]]] = {}
    for st in stages:
        stage_lr = args.lr * (0.5 if st == "matting_ft" else 1.0)
        stage_wd = 0.05 if st == "matting_ft" else 0.01  # Paper Appendix B.1 & B.2
        stage_clip = 5.0 if st == "matting_ft" else 1.0  # Paper Appendix B.1 & B.2
        gstep, hist = run_curriculum_stage(
            model=model,
            tokenizer=tokenizer,
            stage=st,
            steps=args.steps,
            batch_size=args.batch_size,
            base_lr=stage_lr,
            weight_decay=stage_wd,
            grad_clip=stage_clip,
            device=device,
            writer=writer,
            global_step_offset=gstep,
            seed=args.seed + gstep,
        )
        histories[st] = hist

    # 保存 Checkpoint（包含模型权重与配置，供 test.py 独立加载）
    ckpt_path = out_dir / "wevisone_ckpt.pt"
    torch.save({"cfg": cfg.__dict__, "state_dict": model.state_dict()}, ckpt_path)
    save_training_visualizations(model, tokenizer, histories, out_dir, device)
    writer.close()

    print(f"\n[Done] Checkpoint saved to: {ckpt_path}")
    print(f"[Done] Plots saved to: {out_dir / 'train_curves.png'} & {out_dir / 'train_pixel_preview.png'}")


if __name__ == "__main__":
    main()
