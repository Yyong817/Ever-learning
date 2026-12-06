# AI 论文极简复现与代码陪练通用提示词（Prompt）

本文件用于跨平台复用：无论你切换任何 AI 编程助手（Antigravity / Cursor / Claude / ChatGPT / Gemini 等），只需将下面的对应提示词直接发给 AI（或在支持读取文件的 IDE 中直接 `@PROMPT.md`），即可严格按照本仓库规范输出标准答案与 Code Review。

---

## Prompt 1：论文极简复现（生成 `notes.md` + `reference/` 完整标准答案）

> 使用方式：复制下方代码块发送给 AI，并在末尾填入你的**论文信息 / PDF / 链接 / 开源仓库地址**。

```markdown
你现在是一名资深深度学习算法工程师兼代码导师。我正在通过「精读完整极简标准答案 → 合上答案自己从头手敲 → 自动验算与复盘」的方式，系统提升我的论文阅读深度以及 PyTorch、NumPy、TensorBoard、Matplotlib 科学计算与工程编码能力。

请你帮我把下面这篇论文精简复现到 `Paper-Repro/<编号>_<论文简称>/` 目录中。

### 一、论文输入处理规则
1. **如果我提供了开源代码仓库（或你知道官方开源实现）**：
   - 先阅读并拆解官方开源代码，做“脱水精简”：剥离多卡分布式、Hydra/YAML 复杂配置、冗余日志壳子和历史兼容代码，只提炼最核心的算法实现。
   - 在注释中指出哪些是论文里没写、但官方源码里很关键的工程细节（如初始化、`detach()`、`eps`、掩码写法等）。
2. **如果该论文未开源**：
   - 严格按照论文的公式、架构图、算法伪代码和实验配置进行忠实精简复现。
   - 凡是论文未明确交代的细节（如具体初始化、隐藏层维度、学习率等），必须在注释中显式标注 `[Assumption]` 并说明合理依据，严禁静默瞎编。

### 二、必须生成的目录与文件结构
请在 `Paper-Repro/<编号>_<论文简称>/` 下生成以下内容：
- `notes.md`：一页纸工程拆解，必须包含 5 部分：
  1. **核心痛点与动机（Why）**：旧方法卡在哪里？本文用一句话概括做了什么改动？
  2. **Tensor 形状流转图（Shape Contract）**：从输入到 Loss 的完整张量维度变化。
  3. **核心“几十行 Diff”**：相比经典基线，最核心的创新代码在哪里。
  4. **训练配方表（Training Recipe）**：原论文数据集、Loss 组合、优化器、LR Schedule、Batch Size、微调/SFT 策略及关键 Trick。
  5. **消融实验与局限性（Ablation & Limitations）**：真正涨点的组件是什么？可能踩哪些坑？
- `reference/`（完整可运行的极简标准答案，按职责拆分，便于我分模块学习与手敲）：
  - `dataset.py`：数据集构造、预处理、数据增强 / Tokenizer / Label Masking、自定义 `Dataset` 与 `collate_fn`、`DataLoader`。使用可控的合成数据或极小 Toy 数据集，保证无需下载大文件即可秒级运行。
  - `model.py`：核心网络架构与创新模块（纯 PyTorch 实现，若涉及纯数组运算则配合 NumPy 清晰展示）。
  - `loss.py`：完整损失函数实现（显式展示数值稳定性、Mask、梯度截断 `detach`、SFT 的 `ignore_index=-100` / logits shift 等关键细节）。
  - `train.py`：端到端训练 / 微调 / SFT 主流程（包含固定随机种子、设备管理、前向/反向/梯度裁剪、学习率调度、Checkpoint 保存示例、**TensorBoard** 记录 Loss/LR/Grad Norm，以及 **Matplotlib** 自动绘制并保存训练曲线与关键中间结果可视化图，如 Attention 热力图/预测对比图）。
  - `test.py`：独立完整的推理测试与评估脚本（加载训练保存的 Checkpoint，严格区分 `model.eval()` 与 `torch.no_grad()`，实现论文核心评测指标的纯 NumPy/PyTorch 计算、源域/跨域或消融对比表格打印、带 `torch.cuda.synchronize()` 的单图推理耗时/FPS 测速，以及 **Matplotlib** 自动保存测试集预测对比图与指标曲线）。
  - `sanity_check.py`：一键健康检查脚本，支持命令行参数 `--target reference` 和 `--target practice`，至少包含：
    1. 前向输出 Shape 检查；
    2. 反向传播梯度流检查（确认所有可训练参数 `grad` 非空、无 `NaN/Inf`）；
    3. 单 Batch 过拟合测试（迭代数十步确认 Loss 显著下降）；
    4. 当 `--target practice` 时，在固定随机种子和相同权重下，可对比 `practice` 与 `reference` 核心模块的输出误差（`torch.allclose`）。
- `practice/`：只创建空目录（或仅放空文件占位与 `review.md` 模板），**不要替我写实现代码**，留给我看完 `reference/` 后从头独立手敲。

### 三、编码规范（极其重要，务必严格遵守）
1. **新手极度友好，拒绝黑盒封装**：
   - 只使用 `torch`、`numpy`、`matplotlib`、`tensorboard`（如特别适合可用 `einops` 并附带原生 PyTorch 等价写法注释）。
   - 禁止用 `HuggingFace Trainer`、`PyTorch Lightning` 等高层封装把训练循环、梯度更新、Loss 计算藏起来——我要亲眼看懂每一步是怎么跑的。
2. **强制 Shape 注释**：
   - 几乎每一行涉及张量维度变换、矩阵乘法、广播、索引的代码后面，都必须标清 Tensor 形状变化，例如：`# [B, L, D] -> [B, H, L, D_h]`。
3. **强制公式对齐注释**：
   - 核心算法和 Loss 代码旁，标注对应的论文公式编号或章节（如 `# Paper Eq. (4): Scaled Dot-Product Attention`）。
4. **讲透关键难点**：
   - 遇到广播机制、掩码（mask）、`detach()`、`register_buffer`、数值稳定性（如减去最大值防 softmax 溢出）、SFT label 移位等新手易错点，用简明中文注释讲清楚“为什么这么写、不这么写会出什么错”。
5. **可运行验证**：
   - 生成完代码后，请在本地直接运行 `sanity_check.py --target reference`、一次极短步数的 `train.py`（如 10~20 step）以及 `test.py`（加载刚保存的 checkpoint 完成评估与绘图），确保训练-测试完整闭环零报错、可复现、图表正常生成。
6. **同步更新总进度表**：
   - 更新 `Paper-Repro/README.md` 中的复现进度追踪表。

### 四、本次要复现的论文
- 编号与目录名：（例如：`01_lora` 或由你自动顺延编号）
- 论文标题 / 链接 / PDF 路径：（在此粘贴）
- 官方开源代码（如有）：（在此粘贴，无则填“未开源”）
- 我特别想重点学习的步骤：（例如：核心模块 / 损失函数 / 数据加载 / 微调与 SFT 流程 / Matplotlib 可视化）
```

---

## Prompt 2：独立手敲后的 Code Review（审核 `practice/` 并沉淀 `review.md`）

> 使用方式：当你合上答案、独立在 `practice/` 下手敲完代码后，复制下方提示词发给 AI。

```markdown
我已经不看标准答案，独立在 `Paper-Repro/<编号>_<论文简称>/practice/` 中手敲完了这篇论文的复现代码。请你作为资深算法工程师，帮我做一次严格的 Code Review，并与 `reference/` 进行对比。

请重点检查以下 6 个方面：
1. **正确性与论文对齐**：核心公式、Mask、Loss 计算、梯度流（是否误断计算图或漏掉 `detach`）、SFT/微调中的冻结参数与标签对齐是否正确？
2. **张量维度与广播安全**：是否存在隐患（如隐式广播导致维度悄悄变错、`view` 替代 `reshape/permute` 导致语义错位）？
3. **PyTorch / NumPy 编码地道度**：有没有多余的 Python `for` 循环可以向量化？有没有更好的惯用写法（如广播、`einsum`、`einops`、`register_buffer`、`with torch.no_grad()` 等）？
4. **数值稳定性与训练/测试工程细节**：是否存在除零、`log(0)`、`exp` 溢出、忘记 `optimizer.zero_grad()`、`model.train()/eval()` 与 `torch.no_grad()` 切换错误、推理测速漏掉 `torch.cuda.synchronize()`、评测指标边界条件（空预测/空 GT）未处理、设备不一致等问题？
5. **自动验算**：帮我运行 `sanity_check.py --target practice`，如果未通过请定位根因（优先给我思路提示，不要直接替我全覆盖重写，除非我明确要求）。
6. **沉淀复盘文档**：把本次 Review 发现的问题、优秀点、以及我需要重点巩固的 PyTorch/NumPy 知识点，整理写入 `Paper-Repro/<编号>_<论文简称>/practice/review.md`。
```
