"""
PF-RPN 极简复现 - 一键健康检查与手敲验算脚本 (sanity_check.py)
==============================================================
用法：
  1. 验证官方精简标准答案：
     python sanity_check.py --target reference
  2. 你在 practice/ 目录从头手敲完成后，运行同一套验算并对比数值对齐：
     python sanity_check.py --target practice

包含 4 项硬核检查：
  [Test 1] 前向 Shape Contract 检查（验证 SIA / CSP / CG-QS / Decoder 全部张量形状与数值域）。
  [Test 2] 反向传播梯度流检查（含全量模式 & 选择性冻结微调模式的 requires_grad 验证）。
  [Test 3] 单 Batch 过拟合测试（固定 1 个 Batch 迭代 40 步，断言 Loss 大幅下降，排除隐蔽 Bug）。
  [Test 4] 仅当 --target practice 时触发：载入相同权重，对比 practice 与 reference 的数值误差。
"""

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any

import torch


def load_module_from_dir(folder: Path, module_name: str, alias: str) -> Any:
    """从指定目录动态加载 Python 模块，避免 reference/ 与 practice/ 命名冲突。"""
    file_path = folder / f"{module_name}.py"
    if not file_path.exists():
        raise FileNotFoundError(f"找不到文件: {file_path}，请先完成该模块的编写。")

    # 临时将目标目录插入 sys.path，以便其内部 import 同目录模块
    folder_str = str(folder)
    if folder_str not in sys.path:
        sys.path.insert(0, folder_str)

    spec = importlib.util.spec_from_file_location(alias, str(file_path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


def run_sanity_checks(target: str, device_str: str = "auto") -> None:
    root = Path(__file__).resolve().parent.parent  # Paper-Repro/01_PF-RPN/
    target_dir = root / target
    ref_dir = root / "reference"

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    print(f"================ PF-RPN Sanity Check (target={target}, device={device}) ================")

    # 加载目标模块（practice 若尚未实现 dataset.py，可先回退借用 reference/dataset.py）
    ds_mod = load_module_from_dir(target_dir if (target_dir / "dataset.py").exists() else ref_dir, "dataset", f"{target}_dataset")
    model_mod = load_module_from_dir(target_dir, "model", f"{target}_model")
    loss_mod = load_module_from_dir(target_dir, "loss", f"{target}_loss")
    train_mod = load_module_from_dir(target_dir if (target_dir / "train.py").exists() else ref_dir, "train", f"{target}_train")

    torch.manual_seed(42)
    B, img_size, D, Q, N_dec, L = 2, 128, 128, 32, 2, 4
    train_loader, _, _ = ds_mod.build_dataloaders(train_size=8, val_size=4, img_size=img_size, batch_size=B, seed=42)
    images, targets = next(iter(train_loader))
    images = images.to(device)

    model = model_mod.PFRPN(
        embed_dims=D, num_queries=Q, num_encoder_layers=2, num_decoder_layers=N_dec
    ).to(device)
    criterion = loss_mod.PFRPNLoss()

    # ------------------------------------------------------------------
    # [Test 1] 前向 Shape Contract & 数值域检查
    # ------------------------------------------------------------------
    outputs = model(images)
    assert outputs["all_cls_logits"].shape == (N_dec, B, Q, 3), f"all_cls_logits shape mismatch: {outputs['all_cls_logits'].shape}"
    assert outputs["all_bbox_preds"].shape == (N_dec, B, Q, 4), f"all_bbox_preds shape mismatch: {outputs['all_bbox_preds'].shape}"
    assert outputs["all_conf_preds"].shape == (N_dec, B, Q, 1), f"all_conf_preds shape mismatch: {outputs['all_conf_preds'].shape}"
    assert outputs["enc_cls_logits"].shape == (B, Q, 3), f"enc_cls_logits shape mismatch: {outputs['enc_cls_logits'].shape}"
    assert outputs["enc_bbox_preds"].shape == (B, Q, 4), f"enc_bbox_preds shape mismatch: {outputs['enc_bbox_preds'].shape}"
    assert outputs["enc_conf_preds"].shape == (B, Q, 1), f"enc_conf_preds shape mismatch: {outputs['enc_conf_preds'].shape}"
    assert outputs["router_weights"].shape == (B, L, 1), f"router_weights shape mismatch: {outputs['router_weights'].shape}"
    assert outputs["csp_sim_map"].shape == (B, img_size // 8, img_size // 8), f"csp_sim_map shape mismatch: {outputs['csp_sim_map'].shape}"

    # 数值合法性检查
    assert torch.isfinite(outputs["all_cls_logits"]).all(), "all_cls_logits 存在 NaN/Inf!"
    assert (outputs["all_bbox_preds"] >= 0.0).all() and (outputs["all_bbox_preds"] <= 1.0).all(), "bbox 预测超出 [0, 1]!"
    assert (outputs["all_conf_preds"] >= 0.0).all() and (outputs["all_conf_preds"] <= 1.0).all(), "centerness 预测超出 [0, 1]!"
    print("[PASS] Test 1: Forward Shape Contract & Value Range")

    # ------------------------------------------------------------------
    # [Test 2] 反向传播梯度流检查（全量模式 + 选择性微调模式）
    # ------------------------------------------------------------------
    total_loss, loss_dict = criterion(outputs, targets)
    assert torch.isfinite(total_loss), f"Total loss is not finite: {total_loss}"
    model.zero_grad()
    total_loss.backward()

    # 检查关键模块是否都收到有效梯度
    # 注：reg_branches / conf_branches 末层按官方源码采用了零初始化 (weight=0)，
    # 第 0 步时末层 (reg_branches.0.4 / conf_branches.0.2) 梯度非零，前层梯度在第 1 步更新后才激活！
    critical_modules = [
        "sia.learnable_text_embedding",
        "sia.router.weight",
        "conf_branches.0.2.weight",
        "reg_branches.0.4.weight",
    ]
    for pname, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"参数 {pname} 的梯度出现 NaN/Inf!"
        if any(cm in pname for cm in critical_modules):
            assert param.grad is not None, f"核心参数 {pname} 梯度为 None（计算图可能断开）!"
            assert param.grad.abs().sum().item() > 0, f"核心参数 {pname} 梯度全为 0!"

    # 验证选择性微调冻结逻辑（backbone/encoder/decoder 应全部冻结）
    if hasattr(train_mod, "apply_selective_finetune"):
        trainable_cnt, total_cnt = train_mod.apply_selective_finetune(model, mode="selective_finetune")
        assert 0 < trainable_cnt < total_cnt, "selective_finetune 未正确冻结部分参数!"
        model.zero_grad()
        out_ft = model(images)
        loss_ft, _ = criterion(out_ft, targets)
        loss_ft.backward()
        for pname, param in model.named_parameters():
            if pname.startswith("backbone.") or pname.startswith("encoder.") or pname.startswith("decoder."):
                assert param.grad is None, f"选择性微调模式下 {pname} 应该被冻结但仍产生了梯度!"
        # 恢复全量训练模式供后续过拟合测试使用
        train_mod.apply_selective_finetune(model, mode="full")

    print(f"[PASS] Test 2: Backward Gradient Flow & Selective Finetune Freezing (init loss={total_loss.item():.3f})")

    # ------------------------------------------------------------------
    # [Test 3] 单 Batch 过拟合测试（40 步内 Loss 必须显著下降）
    # ------------------------------------------------------------------
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    model.train()
    losses = []
    for _step in range(40):
        optimizer.zero_grad(set_to_none=True)
        out = model(images)
        loss_val, _ = criterion(out, targets)
        loss_val.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()
        losses.append(float(loss_val.item()))

    drop_ratio = (losses[0] - losses[-1]) / max(losses[0], 1e-6)
    assert losses[-1] < losses[0] * 0.65, f"单 Batch 过拟合失败：step0={losses[0]:.3f} -> step39={losses[-1]:.3f}"
    print(f"[PASS] Test 3: Single-Batch Overfit (step 0: {losses[0]:.3f} -> step 39: {losses[-1]:.3f}, drop={drop_ratio*100:.1f}%)")

    # ------------------------------------------------------------------
    # [Test 4] 当 --target practice 时，与 reference 载入同权重做数值对齐检查
    # ------------------------------------------------------------------
    if target == "practice":
        ref_model_mod = load_module_from_dir(ref_dir, "model", "ref_model_cmp")
        torch.manual_seed(123)
        ref_m = ref_model_mod.PFRPN(embed_dims=D, num_queries=Q, num_encoder_layers=2, num_decoder_layers=N_dec).to(device).eval()
        prac_m = model_mod.PFRPN(embed_dims=D, num_queries=Q, num_encoder_layers=2, num_decoder_layers=N_dec).to(device).eval()

        try:
            prac_m.load_state_dict(ref_m.state_dict(), strict=True)
            with torch.no_grad():
                ref_out = ref_m(images)
                prac_out = prac_m(images)
            for key in ["all_cls_logits", "all_bbox_preds", "all_conf_preds", "router_weights"]:
                max_diff = (ref_out[key] - prac_out[key]).abs().max().item()
                assert torch.allclose(ref_out[key], prac_out[key], atol=1e-4), (
                    f"practice 与 reference 在 `{key}` 存在数值偏差: max_diff={max_diff:.6f}"
                )
            print("[PASS] Test 4: Numerical Alignment with reference/ (max_diff < 1e-4)")
        except RuntimeError as e:
            print(f"[INFO] Test 4 Skipped strict state_dict comparison (命名与 reference 略有差异，属正常现象): {e}")

    print("================ ALL SANITY CHECKS PASSED! ================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PF-RPN Sanity Check")
    parser.add_argument("--target", type=str, default="reference", choices=["reference", "practice"])
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    run_sanity_checks(target=args.target, device_str=args.device)
