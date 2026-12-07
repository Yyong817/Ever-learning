"""
02_WeVisOne 一键自动化健康检查脚本 (sanity_check.py)

支持：
  python sanity_check.py --target reference
  python sanity_check.py --target practice

检查项目：
1. 前向输出 Shape Contract 检查（VLM Logits + 像素解码器 S/1、S/2、Coarse 三尺度输出）；
2. 三阶段课程微调的冻结与反向梯度流检查（sft_s1 / sft_s3_joint / matting_ft）：
   验证冻结参数 grad 为 None，可训练参数 grad 非空且无 NaN/Inf；
3. 单 Batch 过拟合测试（验证 Loss 显著下降，确认优化与反向链路完全打通）；
4. 当 --target practice 时，在固定随机种子与相同权重下，使用 torch.allclose 逐项对比
   practice 与 reference 的核心像素解码器输出与损失数值误差。
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Tuple

import torch


def _load_target_modules(target_dir: Path, prefix: str) -> Tuple[ModuleType, ModuleType, ModuleType]:
    """动态加载指定目录（reference/ 或 practice/）下的 dataset, model, loss 模块。"""
    if not target_dir.exists():
        raise FileNotFoundError(f"Target directory not found: {target_dir}")

    loaded = []
    for mod_name in ("dataset", "model", "loss"):
        file_path = target_dir / f"{mod_name}.py"
        if not file_path.exists():
            raise FileNotFoundError(f"Missing required file: {file_path}")
        spec = importlib.util.spec_from_file_location(f"{prefix}_{mod_name}", file_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[f"{prefix}_{mod_name}"] = module
        spec.loader.exec_module(module)
        loaded.append(module)
    return loaded[0], loaded[1], loaded[2]


def check_forward_shapes(ds_mod: ModuleType, model_mod: ModuleType, device: torch.device) -> None:
    print("[Check 1/4] Forward Shape Contract ...")
    torch.manual_seed(0)
    tok = ds_mod.UnifiedPerceptionTokenizer()
    cfg = model_mod.WeVisOneConfig(
        vocab_size=tok.vocab_size, img_token_id=tok.img_id, obj_token_id=tok.obj_id
    )
    model = model_mod.WeVisOneVL(cfg).to(device)
    ds = ds_mod.WeVisOneToyDataset(num_samples=4, mode="sft_s3_joint", seed=0, tokenizer=tok)
    batch = ds_mod.wevisone_collate_fn([ds[0], ds[1], ds[2], ds[3]], pad_id=tok.pad_id)

    outputs = model(
        images=batch["images"].to(device),
        input_ids=batch["input_ids"].to(device),
        attention_mask=batch["attention_mask"].to(device),
        obj_positions=[p.to(device) if p is not None else None for p in batch["obj_positions"]],
        obj_boxes=[b.to(device) if b is not None else None for b in batch["obj_boxes"]],
        run_mask_decoder=True,
    )

    b, l_seq = batch["input_ids"].shape
    s = cfg.image_size
    assert tuple(outputs["lm_logits"].shape) == (b, l_seq, tok.vocab_size), (
        f"Unexpected lm_logits shape: {outputs['lm_logits'].shape}"
    )
    assert tuple(outputs["pre_norm_hidden"].shape) == (b, l_seq, cfg.llm_dim)
    assert len(outputs["premerge_maps"]) == cfg.msda_num_levels

    checked_pixel = 0
    for idx, dec in enumerate(outputs["decoder_outputs"]):
        if dec is None:
            continue
        q = int(batch["obj_boxes"][idx].shape[0])
        assert tuple(dec["mask_logits"].shape) == (q, s, s)
        assert tuple(dec["mask_logits_aux"].shape) == (q, s // 2, s // 2)
        assert tuple(dec["mask_logits_coarse"].shape) == (q, s // 2, s // 2)
        checked_pixel += 1
    assert checked_pixel > 0, "Batch must contain at least one pixel-level sample"
    print(f"  PASS: lm_logits={tuple(outputs['lm_logits'].shape)}, checked {checked_pixel} pixel samples at S={s}, S/2={s//2}.")


def check_gradient_flow(
    ds_mod: ModuleType, model_mod: ModuleType, loss_mod: ModuleType, device: torch.device
) -> None:
    print("[Check 2/4] Curriculum Stage Freeze & Backward Gradient Flow ...")
    tok = ds_mod.UnifiedPerceptionTokenizer()

    for stage in ("sft_s1", "sft_s3_joint", "matting_ft"):
        torch.manual_seed(7)
        cfg = model_mod.WeVisOneConfig(
            vocab_size=tok.vocab_size, img_token_id=tok.img_id, obj_token_id=tok.obj_id
        )
        model = model_mod.WeVisOneVL(cfg).to(device)
        model.configure_trainable_stage(stage)

        ds = ds_mod.WeVisOneToyDataset(num_samples=4, mode=stage, seed=7, tokenizer=tok)
        batch = ds_mod.wevisone_collate_fn([ds[0], ds[1], ds[2], ds[3]], pad_id=tok.pad_id)

        model.zero_grad(set_to_none=True)
        outputs = model(
            images=batch["images"].to(device),
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            obj_positions=[p.to(device) if p is not None else None for p in batch["obj_positions"]],
            obj_boxes=[b.to(device) if b is not None else None for b in batch["obj_boxes"]],
            run_mask_decoder=(stage != "sft_s1"),
        )
        loss_dict = loss_mod.compute_joint_sft_loss(
            model=model,
            outputs=outputs,
            labels=batch["labels"].to(device),
            obj_masks=[m.to(device) if m is not None else None for m in batch["obj_masks"]],
            stage=stage,
        )
        loss = loss_dict["loss"]
        assert torch.isfinite(loss), f"[{stage}] Non-finite loss: {loss}"
        loss.backward()

        trainable_with_grad, missing_grad, frozen_leaked = 0, [], []
        for name, param in model.named_parameters():
            if param.requires_grad:
                if param.grad is None:
                    missing_grad.append(name)
                else:
                    assert torch.isfinite(param.grad).all(), f"[{stage}] NaN/Inf grad in {name}"
                    trainable_with_grad += 1
            else:
                if param.grad is not None:
                    frozen_leaked.append(name)

        assert not frozen_leaked, f"[{stage}] Frozen params received grad: {frozen_leaked[:5]}"
        # 注意：SFT-S1 的 LLM pos_embed 末尾未用到的位置梯度为 0 但非 None；所有可训参数都应有 grad
        assert not missing_grad, f"[{stage}] Trainable params missing grad: {missing_grad[:5]}"
        print(f"  PASS [{stage:12s}]: loss={float(loss.detach()):.4f}, {trainable_with_grad} trainable tensors got finite grads.")


def check_single_batch_overfit(
    ds_mod: ModuleType, model_mod: ModuleType, loss_mod: ModuleType, device: torch.device
) -> None:
    print("[Check 3/4] Single-Batch Overfit Test (25 steps, sft_s3_joint) ...")
    torch.manual_seed(42)
    tok = ds_mod.UnifiedPerceptionTokenizer()
    cfg = model_mod.WeVisOneConfig(
        vocab_size=tok.vocab_size, img_token_id=tok.img_id, obj_token_id=tok.obj_id
    )
    model = model_mod.WeVisOneVL(cfg).to(device)
    model.configure_trainable_stage("sft_s3_joint")

    ds = ds_mod.WeVisOneToyDataset(num_samples=4, mode="sft_s3_joint", seed=42, tokenizer=tok)
    batch = ds_mod.wevisone_collate_fn([ds[0], ds[1], ds[2], ds[3]], pad_id=tok.pad_id)
    images = batch["images"].to(device)
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["labels"].to(device)
    obj_positions = [p.to(device) if p is not None else None for p in batch["obj_positions"]]
    obj_boxes = [b.to(device) if b is not None else None for b in batch["obj_boxes"]]
    obj_masks = [m.to(device) if m is not None else None for m in batch["obj_masks"]]

    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    losses = []
    for _ in range(25):
        opt.zero_grad(set_to_none=True)
        out = model(
            images, input_ids, attention_mask,
            obj_positions=obj_positions, obj_boxes=obj_boxes, run_mask_decoder=True,
        )
        loss = loss_mod.compute_joint_sft_loss(
            model, out, labels, obj_masks, stage="sft_s3_joint"
        )["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))

    ratio = losses[-1] / max(losses[0], 1e-8)
    assert losses[-1] < losses[0] * 0.5, f"Overfit failed: start={losses[0]:.4f}, end={losses[-1]:.4f}"
    print(f"  PASS: loss dropped from {losses[0]:.4f} -> {losses[-1]:.4f} ({ratio * 100:.1f}% of initial).")


def check_numerical_alignment(
    ref_mods: Tuple[ModuleType, ModuleType, ModuleType],
    prac_mods: Tuple[ModuleType, ModuleType, ModuleType],
    device: torch.device,
) -> None:
    print("[Check 4/4] Numerical Alignment (practice vs reference, torch.allclose) ...")
    ref_ds, ref_model_mod, ref_loss_mod = ref_mods
    _, prac_model_mod, prac_loss_mod = prac_mods

    torch.manual_seed(123)
    tok = ref_ds.UnifiedPerceptionTokenizer()
    ref_cfg = ref_model_mod.WeVisOneConfig(
        vocab_size=tok.vocab_size, img_token_id=tok.img_id, obj_token_id=tok.obj_id
    )
    prac_cfg = prac_model_mod.WeVisOneConfig(
        vocab_size=tok.vocab_size, img_token_id=tok.img_id, obj_token_id=tok.obj_id
    )

    ref_net = ref_model_mod.WeVisOneVL(ref_cfg).to(device).eval()
    prac_net = prac_model_mod.WeVisOneVL(prac_cfg).to(device).eval()
    prac_net.load_state_dict(ref_net.state_dict(), strict=True)

    ds = ref_ds.WeVisOneToyDataset(num_samples=2, mode="matting_ft", seed=123, tokenizer=tok)
    batch = ref_ds.wevisone_collate_fn([ds[0], ds[1]], pad_id=tok.pad_id)

    kwargs = dict(
        images=batch["images"].to(device),
        input_ids=batch["input_ids"].to(device),
        attention_mask=batch["attention_mask"].to(device),
        obj_positions=[p.to(device) for p in batch["obj_positions"]],
        obj_boxes=[b.to(device) for b in batch["obj_boxes"]],
        run_mask_decoder=True,
    )
    with torch.no_grad():
        ref_out = ref_net(**kwargs)
        prac_out = prac_net(**kwargs)

    assert torch.allclose(ref_out["lm_logits"], prac_out["lm_logits"], atol=1e-5, rtol=1e-4), (
        "lm_logits mismatch between practice and reference!"
    )
    for key in ("mask_logits", "mask_logits_aux", "mask_logits_coarse"):
        a = ref_out["decoder_outputs"][0][key]
        b = prac_out["decoder_outputs"][0][key]
        max_diff = float((a - b).abs().max())
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4), (
            f"Decoder output '{key}' mismatch! max_diff={max_diff:.2e}"
        )

    gt_mask = batch["obj_masks"][0].to(device)
    ref_seg = ref_loss_mod.compute_seg_loss(ref_out["decoder_outputs"][0], gt_mask)
    prac_seg = prac_loss_mod.compute_seg_loss(prac_out["decoder_outputs"][0], gt_mask)
    assert torch.allclose(ref_seg, prac_seg, atol=1e-5), (
        f"compute_seg_loss mismatch: ref={ref_seg.item():.6f}, prac={prac_seg.item():.6f}"
    )

    ref_mat, _ = ref_loss_mod.compute_matting_loss(ref_out["decoder_outputs"][0], gt_mask)
    prac_mat, _ = prac_loss_mod.compute_matting_loss(prac_out["decoder_outputs"][0], gt_mask)
    assert torch.allclose(ref_mat, prac_mat, atol=1e-4), (
        f"compute_matting_loss mismatch: ref={ref_mat.item():.6f}, prac={prac_mat.item():.6f}"
    )
    print("  PASS: practice matches reference within tolerance (atol=1e-5) on VLM, Decoder & Losses!")


def main() -> None:
    parser = argparse.ArgumentParser(description="WeVisOne-VL Sanity Check")
    parser.add_argument("--target", type=str, default="reference", choices=["reference", "practice"])
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent  # 02_WeVisOne/
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Running Sanity Check for target='{args.target}' on {device} ===")

    target_mods = _load_target_modules(base_dir / args.target, prefix=args.target)
    check_forward_shapes(target_mods[0], target_mods[1], device)
    check_gradient_flow(target_mods[0], target_mods[1], target_mods[2], device)
    check_single_batch_overfit(target_mods[0], target_mods[1], target_mods[2], device)

    if args.target == "practice":
        ref_mods = _load_target_modules(base_dir / "reference", prefix="reference")
        check_numerical_alignment(ref_mods, target_mods, device)
    else:
        print("[Check 4/4] Skipped (reference vs practice alignment runs only with --target practice).")

    print(f"\nALL CHECKS PASSED for '{args.target}'!")


if __name__ == "__main__":
    main()
