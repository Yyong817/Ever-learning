# 02_WeVisOne 独立手敲复盘记录 (review.md)

> 完成 `practice/` 下的 `dataset.py` → `model.py` → `loss.py` → `train.py` → `test.py` 后，运行：
> ```bash
> python reference/sanity_check.py --target practice
> ```
> 并唤起 `/paper-repro-coach` 进行六维 Code Review，复盘内容将沉淀在此文件。

## 1. 自动验算结果
- [ ] Shape Contract 检查
- [ ] 三阶段冻结与反向梯度流检查 (`sft_s1` / `sft_s3_joint` / `matting_ft`)
- [ ] 单 Batch 过拟合测试
- [ ] `practice` vs `reference` 数值对齐 (`torch.allclose`)

## 2. 本次手敲踩坑点与修复

## 3. 代码亮点

## 4. 需要重点巩固的 PyTorch / NumPy 知识点
