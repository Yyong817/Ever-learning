---
name: paper-repro-coach
description: >-
  Guides deep learning paper minimal reproduction and hands-on coding practice
  in PyTorch/NumPy. Use when the user wants to (1) minimally reproduce an AI/ML
  paper into `Paper-Repro/<id>_<short_name>/` with `notes.md`, modular
  `reference/` code, `sanity_check.py`, and an empty `practice/` workspace, or
  (2) get a strict Code Review comparing their hand-written `practice/`
  implementation against `reference/` and record takeaways in `review.md`.
---

# AI 论文极简复现与代码陪练（Paper Repro Coach）

以「精读极简标准答案 → 合上答案独立手敲 → 自动验算与复盘」的闭环方式，辅助用户系统提升论文精读深度以及 PyTorch、NumPy、TensorBoard、Matplotlib 的科学计算与工程编码能力。

## 模式识别

根据用户意图选择对应模式：

- **模式一：论文极简复现（Reproduce）** — 用户提供论文标题、链接、PDF 或开源仓库地址，要求生成 `notes.md` 与 `reference/` 标准答案。
  - 若用户未提供论文信息或目录名，先简短询问：论文标题/链接/PDF、是否有官方开源代码、期望的编号与目录名（默认顺延 `Paper-Repro/` 下现有编号）、以及重点想学习的模块。
- **模式二：独立手敲 Code Review（Review）** — 用户已在 `Paper-Repro/<编号>_<论文简称>/practice/` 中手敲完代码，要求对照 `reference/` 进行审核、自动验算并沉淀 `review.md`。

---

## 模式一：论文极简复现

目标目录：`Paper-Repro/<编号>_<论文简称>/`

### 1. 论文输入处理规则

1. **有官方开源代码（或已知官方实现）**：
   - 先阅读并拆解官方源码，进行“脱水精简”：剥离多卡分布式、Hydra/YAML 复杂配置、冗余日志壳子和历史兼容代码，只提炼最核心的算法实现。
   - 在代码注释中明确指出哪些是论文正文没写、但官方源码里非常关键的工程细节（如权重初始化、`detach()`、`eps`、掩码写法等）。
2. **未开源论文**：
   - 严格按照论文的公式、架构图、算法伪代码和实验配置进行忠实精简复现。
   - 凡是论文未明确交代的细节（如具体初始化、隐藏层维度、学习率等），必须在注释中显式标注 `[Assumption]` 并说明合理依据，严禁静默臆测。

### 2. 必须生成的目录与文件结构

在 `Paper-Repro/<编号>_<论文简称>/` 下生成：

- **`notes.md`（一页纸工程拆解，必须包含以下 5 部分）**：
  1. **核心痛点与动机（Why）**：旧方法卡在哪里？用一句话概括本文核心改动。
  2. **Tensor 形状流转图（Shape Contract）**：从输入到 Loss 的完整张量维度变化。
  3. **核心“几十行 Diff”**：相比经典基线，最核心的创新代码在哪里。
  4. **训练配方表（Training Recipe）**：原论文数据集、Loss 组合、优化器、LR Schedule、Batch Size、微调/SFT 策略及关键 Trick。
  5. **消融实验与局限性（Ablation & Limitations）**：真正涨点的组件是什么？可能踩哪些坑？

- **`reference/`（完整可运行的极简标准答案，按职责拆分）**：
  - `dataset.py`：数据集构造、预处理、数据增强 / Tokenizer / Label Masking、自定义 `Dataset` 与 `collate_fn`、`DataLoader`。使用可控合成数据或极小 Toy 数据集，保证无需下载大文件即可秒级运行。
  - `model.py`：核心网络架构与创新模块（纯 PyTorch 实现，涉及纯数组运算时配合 NumPy 清晰展示）。
  - `loss.py`：完整损失函数实现（显式展示数值稳定性、Mask、梯度截断 `detach`、SFT 的 `ignore_index=-100` / logits shift 等关键细节）。
  - `train.py`：端到端训练 / 微调 / SFT 主流程，包含：
    - 固定随机种子与设备管理；
    - 前向 / 反向 / 梯度裁剪 / 学习率调度 / Checkpoint 保存；
    - **TensorBoard** 记录 Loss / LR / Grad Norm；
    - **Matplotlib** 自动绘制并保存训练曲线与关键中间结果可视化图（如 Attention 热力图、预测对比图等）。
  - `test.py`：独立完整的推理测试与评估脚本，包含：
    - 加载训练保存的 Checkpoint；
    - 严格区分 `model.eval()` 与 `torch.no_grad()`；
    - 论文核心评测指标的纯 NumPy / PyTorch 计算、源域/跨域或消融对比表格打印；
    - 带 `torch.cuda.synchronize()` 的单图推理耗时 / FPS 测速；
    - **Matplotlib** 自动保存测试集预测对比图与指标曲线。
  - `sanity_check.py`：一键健康检查脚本，支持 `--target reference` 和 `--target practice`，至少包含：
    1. 前向输出 Shape 检查；
    2. 反向传播梯度流检查（所有可训练参数 `grad` 非空、无 `NaN/Inf`）；
    3. 单 Batch 过拟合测试（迭代数十步确认 Loss 显著下降）；
    4. 当 `--target practice` 时，在固定随机种子和相同权重下，对比 `practice` 与 `reference` 核心模块的输出误差（`torch.allclose`）。

- **`practice/`**：
  - 只创建空目录（或仅放空文件占位与 `review.md` 模板）。
  - **严禁替用户编写实现代码**，留给用户精读 `reference/` 后独立从头手敲。

### 3. 编码规范（务必严格遵守）

1. **新手友好，拒绝黑盒封装**：
   - 仅使用 `torch`、`numpy`、`matplotlib`、`tensorboard`（如特别适合可用 `einops` 并附带原生 PyTorch 等价写法注释）。
   - 禁止使用 `HuggingFace Trainer`、`PyTorch Lightning` 等高层封装隐藏训练循环、梯度更新与 Loss 计算。
2. **强制 Shape 注释**：
   - 几乎每一行涉及张量维度变换、矩阵乘法、广播、索引的代码后，必须标注张量形状变化，例如：`# [B, L, D] -> [B, H, L, D_h]`。
3. **强制公式对齐注释**：
   - 核心算法和 Loss 代码旁，标注对应论文公式编号或章节（如 `# Paper Eq. (4): Scaled Dot-Product Attention`）。
4. **讲透关键难点**：
   - 遇到广播机制、掩码（mask）、`detach()`、`register_buffer`、数值稳定性（如减去最大值防 softmax 溢出）、SFT label 移位等易错点，用简明中文注释说明“为什么这么写、不这么写会出什么错”。

### 4. 可运行验证与进度更新

生成代码后，必须在本地实际运行并验证零报错、图表正常生成：
1. 运行 `sanity_check.py --target reference`；
2. 运行一次极短步数（如 10~20 step）的 `train.py` 并确认 Checkpoint 与可视化图成功落盘；
3. 运行 `test.py` 加载刚保存的 Checkpoint 完成评估、测速与绘图；
4. 若仓库中存在 `Paper-Repro/README.md`，同步更新其中的复现进度追踪表。

---

## 模式二：独立手敲后的 Code Review

当用户在 `Paper-Repro/<编号>_<论文简称>/practice/` 手敲完代码后，对照 `reference/` 执行严格审查：

### 1. 六维审查清单

1. **正确性与论文对齐**：核心公式、Mask、Loss 计算、梯度流（是否误断计算图或漏掉 `detach`）、SFT/微调中的冻结参数与标签对齐是否正确。
2. **张量维度与广播安全**：是否存在隐式广播导致维度静默错位、`view` 替代 `reshape/permute` 导致语义错位等隐患。
3. **PyTorch / NumPy 编码地道度**：是否存在可向量化的冗余 Python `for` 循环；是否有更地道的惯用写法（广播、`einsum`、`einops`、`register_buffer`、`with torch.no_grad()` 等）。
4. **数值稳定性与训练/测试工程细节**：检查除零、`log(0)`、`exp` 溢出、漏写 `optimizer.zero_grad()`、`model.train()/eval()` 与 `torch.no_grad()` 切换错误、推理测速漏掉 `torch.cuda.synchronize()`、评测指标边界条件（空预测/空 GT）未处理、设备不一致等问题。
5. **自动验算**：运行 `sanity_check.py --target practice`。若未通过，定位根因并**优先给出思路提示与关键排查点，不要直接全覆盖替用户重写**（除非用户明确要求直接修改）。
6. **沉淀复盘文档**：将本次 Review 发现的问题、代码亮点、以及需要重点巩固的 PyTorch/NumPy 知识点，整理写入 `Paper-Repro/<编号>_<论文简称>/practice/review.md`。
