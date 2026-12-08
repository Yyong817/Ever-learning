# Paper Repro Coach（`paper-repro-coach`）使用说明

本 Skill 用于辅助完成「**AI 论文极简复现 → 独立手敲代码 → 自动验算与 Code Review**」的学习闭环，已安装为全局 Antigravity Skill，在任意工作区均可直接调用。

---

## 一、快速开始（三步闭环）

### 第 1 步：触发模式一（论文极简复现）

在对话中调用 `/paper-repro-coach` 并提供论文信息：

```text
/paper-repro-coach 帮我复现这篇论文：
- 编号与目录名：01_lora（可选，不填则自动顺延编号）
- 论文：LoRA: Low-Rank Adaptation of Large Language Models（支持标题 / arXiv 链接 / 本地 PDF）
- 官方开源代码：https://github.com/microsoft/LoRA（未开源则填“未开源”）
- 重点想学习的模块：核心网络模块、Loss 与微调流程
```

**AI 将为你生成并验证：**
- `Paper-Repro/<编号>_<论文简称>/notes.md`：一页纸工程拆解（动机、Shape 流转、核心 Diff、训练配方、消融与局限）。
- `Paper-Repro/<编号>_<论文简称>/reference/`：完整可运行的极简标准答案（`dataset.py`、`model.py`、`loss.py`、`train.py`、`test.py`、`sanity_check.py`），逐行标注 Tensor Shape 与论文公式编号，拒绝高层黑盒封装。
- `Paper-Repro/<编号>_<论文简称>/practice/`：仅创建空目录或占位文件，留给你独立手敲。
- 自动运行 `sanity_check.py --target reference`、短步数 `train.py` 和 `test.py`，确保训练-测试-绘图全闭环零报错，并同步更新 `Paper-Repro/README.md`。

---

### 第 2 步：精读答案并独立手敲

1. 先通读 `notes.md`，建立整体架构与张量形状契约（Shape Contract）。
2. 按 `dataset.py → model.py → loss.py → train.py → test.py` 顺序精读 `reference/` 中的注释与实现细节。
3. 合上 `reference/`，在 `Paper-Repro/<编号>_<论文简称>/practice/` 目录下从头独立手敲代码。

---

### 第 3 步：触发模式二（自动验算 + 严格 Code Review）

手敲完成后，发送：

```text
/paper-repro-coach 我已经在 Paper-Repro/01_lora/practice/ 手敲完了，请帮我做 Code Review 并运行 sanity_check
```

**AI 将执行：**
1. **六维严格审查**：对照 `reference/` 检查论文对齐、梯度流与 `detach`、张量维度与广播安全、PyTorch/NumPy 向量化地道度、数值稳定性以及训练/推理工程细节。
2. **自动验算**：运行 `sanity_check.py --target practice`（含 `torch.allclose` 数值对齐检查）。若未通过，优先给出根因排查思路，不直接覆盖你的代码（除非你明确要求修改）。
3. **沉淀复盘**：将本次发现的问题、代码亮点及需要巩固的 PyTorch/NumPy 知识点写入 `practice/review.md`。

---

## 二、模式三：开源模型精简复现与官方权重测试

当你已有论文、开源代码仓库与官方预训练权重，**不需要从零训练或 `practice/` 手敲练习**，只想用纯 PyTorch 精简复现功能等价的核心模型、直接加载现有权重跑通推理测试并达到预期效果时，可触发模式三：

```text
/paper-repro-coach 使用模式三，帮我精简复现模型并用官方权重测试：
- 编号与目录名：02_visual_jev（可选，也可指定目标目录）
- 论文 / 开源仓库：<论文标题或开源仓库地址 / 本地路径>
- 官方权重路径：<本地 .pth/.pt/.safetensors 路径或权重来源>
- 测试输入与预期效果：<例如：用指定测试样本完成推理、输出预测/可视化结果，并与官方模型对齐>
```

**AI 将为你生成并验证：**
- **`model.py`**：纯 PyTorch 精简模型实现，剥离官方仓库中的分布式、Hydra/YAML 复杂配置、训练循环与重型框架封装，严格保留所有影响推理功能与数值精度的关键细节（如归一化 `eps`、位置编码插值、掩码等）并标注 Tensor Shape。
- **`weights.py`**（轻量时合并至 `model.py` 或 `test.py`）：读取 `.pth` / `.pt` / `.bin` / `.safetensors` 权重，完成前缀清洗与键名映射，通过 `strict=True`（或显式核对 `missing_keys` / `unexpected_keys`）确保推理所需参数 100% 精准加载。
- **`test.py`**（或 `infer.py`）：包含与官方一致的预处理、`model.eval()` + `torch.no_grad()` 权重加载推理、真实样本效果输出/可视化及推理耗时统计。
- **`notes.md`（精简版）**：记录 Tensor 形状流转、相比官方仓库剥离的冗余模块以及权重键名映射说明。
- **不生成** `train.py`、`loss.py`、合成训练 `dataset.py`、TensorBoard 日志与 `practice/` 练习区，并在本地实测权重加载与推理达标（若本地有官方环境，额外校验 `max_abs_diff` / `torch.allclose` 数值一致性）。

---

## 三、模式四：无论文开源仓库精简复现与官方权重测试

当你遇到**没有论文、但已开源代码仓库与预训练权重**的工程项目（例如 `Valen-Team/Valen`），想直接基于开源源码用纯 PyTorch 精简复现功能等价的核心模型并用官方权重测试时，可触发模式四：

```text
/paper-repro-coach 使用模式四，帮我基于开源仓库精简复现模型并用官方权重测试：
- 编号与目录名：03_valen_decision_2b（可选，也可指定目标目录）
- 开源仓库：https://github.com/Valen-Team/Valen（或本地仓库路径）
- 官方权重与规格：Valen-Team/Valen-Decision-1.5-2B（HF ID 或本地权重路径）
- 测试输入与预期效果：<例如：用指定测试图片跑通决策/定位推理、输出结果并与官方对齐>
```

**AI 将为你生成并验证：**
- **以源码与配置为唯一事实来源**：直接解析官方仓库源码、`README.md` 与 `config.json`，代码注释采用**源码位置对齐**（标注官方相对文件路径与类/方法名），不再要求论文公式编号。
- **`notes.md`（精简源码拆解版）**：记录项目定位与相比通用底座的核心改动、Tensor 形状流转、相比官方仓库剥离的部署/训练壳子，以及权重键名映射说明。
- **其余产物与验证流程与模式三完全一致**：仅生成 `model.py`、`weights.py`（轻量时可合并）、`test.py`（或 `infer.py`）和精简版 `notes.md`，不生成训练脚本与 `practice/` 手敲区，并在本地实测权重严格加载与真实样本推理达标。

---

## 四、常用进阶用法

- **只复现单个模块 / 指定重点**：在模式一中说明“重点讲透 Attention Mask 与广播细节”，AI 会在对应位置强化中文解析与注释。
- **手敲卡壳时求提示（不剧透完整代码）**：
  ```text
  /paper-repro-coach 我在写 practice/loss.py 的 label shift 时卡住了，先不要直接给答案，给我排查思路。
  ```
- **同步沉淀到 Notion**：完成复现或 Review 后，可以直接说：
  ```text
  把 Paper-Repro/01_lora/notes.md 和 practice/review.md 同步保存到 Notion 的 Ever-learning 页面下
  ```

---

## 五、文件位置与同步说明

- **本地全局 Skill 指令**：`C:\Users\JuWei\.gemini\config\skills\paper-repro-coach\SKILL.md`
- **本地使用说明**：`C:\Users\JuWei\.gemini\config\skills\paper-repro-coach\README.md`
- **Notion 同步版本**：[AI 论文极简复现与代码陪练（Paper Repro Coach）](https://app.notion.com/p/42ff67b6c2c28194bacef52cd2e61758?pvs=204)

如需修改复现规范（例如新增评测指标或调整目录结构），直接编辑 `SKILL.md` 即可立即生效。
