# 01_PF-RPN 手敲实操与复盘笔记 (`practice/review.md`)

> 建议手敲顺序：`dataset.py` → `model.py` → `loss.py` → `train.py` → `test.py`
> 每写完一个模块，运行：`python ../reference/sanity_check.py --target practice`

## 1. 手敲进度自查
- [ ] `dataset.py`：合成数据生成、随机水平翻转同步改框、单类合并 (`positive_maps = [0, 1, 0]`)、`detection_collate_fn`
- [ ] `model.py`：SIA（`AttentionPool2d` + MoE Router + `ContextDecoder`）、CSP（无参数余弦掩码池化 + `.clone()` 防原地报错）、CG-QS（半 Centerness + 半去重 Cls + `.detach()`）
- [ ] `loss.py`：纯 PyTorch GIoU、数值稳定 Focal Loss、匈牙利匹配器、PF-RPN Centerness Target 与 L1 损失
- [ ] `train.py`：选择性冻结 `apply_selective_finetune`、分层学习率 `build_param_groups`、纯 NumPy AR@K 评估、TensorBoard & Matplotlib 绘图
- [ ] `test.py`：加载 Checkpoint + `eval()` / `torch.no_grad()`、多指标评测（`AR@5/10/30`、`AR50/75`、`AR_s/m/l`）、后处理打分对比、`torch.cuda.synchronize()` 精确测速、Matplotlib 测试报告图

## 2. 独立手敲过程中踩过的坑（自己记录）
- *(写代码时遇到 Shape 报错 / NaN / 梯度断流，随手记在这里)*

## 3. AI Code Review 反馈（使用 `PROMPT.md` 中的 Prompt 2 生成）
- *(待完成手敲后由 AI 填充)*
