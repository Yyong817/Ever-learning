# Paper-Repro：论文极简复现与手敲实操实验室

本目录用于将「读论文」与「提升 PyTorch / NumPy / TensorBoard / Matplotlib 编码能力」合二为一。

## 核心学习闭环（标准答案 → 独立手敲 → 自动验算 & Review）

1. **AI 输出完整极简标准答案（`reference/`） + 一页纸工程拆解（`notes.md`）**
   - 若论文开源：阅读并“脱水”精简官方源码，去除复杂框架与冗余配置，只保留纯 PyTorch + NumPy + Matplotlib/TensorBoard 核心实现。
   - 若论文未开源：严格按论文公式、架构图与实验配置进行忠实精简复现，明确标注所有工程假设与公式对应关系。
2. **精读与单步调试**
   - 阅读 `notes.md` 的张量维度流转与训练配方。
   - 在 IDE 中对 `reference/` 打断点单步运行，亲眼观察每个 Tensor 的 `shape`、`dtype`、数值范围及梯度流向。
3. **合上答案，独立从头手敲（`practice/`）**
   - 按模块逐一重写：`dataset.py` → `model.py` → `loss.py` → `train.py` → `test.py`（完整闭环：数据、模型、损失、训练/微调、推理测试与指标评估）。
4. **一键验证 + Diff 复盘**
   - 用同一套 `sanity_check.py` 验证 `practice/` 的前向 Shape、梯度回传、单 Batch 过拟合与数值对齐。
   - 让 AI 对 `practice/` 做 Code Review，把踩过的坑沉淀到 `practice/review.md`。

---

## 单篇论文标准目录结构

> 通用跨 AI 复现与 Code Review 提示词见：[PROMPT.md](./PROMPT.md)（切换任何 AI 工具均可直接复用）。

```text
Paper-Repro/
├── README.md
├── PROMPT.md                    # 跨平台通用 AI 提示词（Prompt 1 复现 + Prompt 2 Code Review）
└── 01_<paper_short_name>/
    ├── notes.md                 # 一页纸拆解：核心痛点 / Shape流转图 / 核心Diff / 训练配方 / 消融结论
    ├── reference/               # AI 提供的完整极简标准答案（新手友好、逐行Shape注释、公式编号对齐）
    │   ├── dataset.py           # 数据集构造、预处理、Tokenizer/Transform、DataLoader / Collate
    │   ├── model.py             # 核心网络架构与创新模块（纯 PyTorch + NumPy）
    │   ├── loss.py              # 损失函数（含数值稳定性与 Mask / Detach 细节）
    │   ├── train.py             # 训练 / 微调 / SFT 主流程 + TensorBoard 日志 + Matplotlib 可视化
    │   ├── test.py              # 推理测试与评估主流程（加载权重、eval/no_grad、论文核心指标、推理耗时、结果可视化）
    │   └── sanity_check.py      # 自动化健康检查（支持 --target reference / practice）
    └── practice/                # 个人从头手敲区（结构与 reference 一致）
        ├── dataset.py
        ├── model.py
        ├── loss.py
        ├── train.py
        ├── test.py
        └── review.md            # 手敲踩坑笔记 & AI Code Review 记录
```

---

## AI 精简复现编码规范（每次复现默认遵守）

- **极简无黑盒**：仅依赖 `torch`、`numpy`、`matplotlib`、`tensorboard`（以及必要的轻量库如 `einops`），不引入臃肿的高层训练框架封装。
- **逐行 Shape 注释**：每次张量维度变换都标明形状（如 `# [B, L, D] -> [B, H, L, D_h]`）。
- **公式与论文对齐**：核心计算旁标明对应的论文公式编号或章节（如 `# Eq. (4)`）。
- **默认可跑通**：使用极小 Toy 数据集或可控合成数据，确保本地几秒~几分钟内即可完整跑通前向、反向、微调/SFT 与曲线可视化。
- **自带监控与绘图**：`train.py` 集成 TensorBoard（Loss、LR、Grad Norm）以及 Matplotlib 结果保存图，方便直观理解训练动态。

---

## 复现进度追踪

| 编号 | 论文简称 | 领域/方向 | 开源代码 | 标准答案 | 独立手敲 | 复盘完成 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| 01 | [01_PF-RPN](./01_PF-RPN/notes.md) | CV / Prompt-Free Universal RPN | [tangqh03/PF-RPN](https://github.com/tangqh03/PF-RPN) | [x] | [ ] | [ ] |
| 02 | [02_WeVisOne](./02_WeVisOne/notes.md) | VLM / Unified Visual Perception (Obj→Pixel) | [Tencent/WeVisOne-VL](https://github.com/Tencent/WeVisOne-VL) | [x] | [ ] | [ ] |
| 03 | [03_valen_decision_2b](./03_valen_decision_2b/notes.md) | VLM / System-One Decision & BBox Grounding（模式四） | [Valen-Team/Valen](https://github.com/Valen-Team/Valen) | [x] | - | - |
