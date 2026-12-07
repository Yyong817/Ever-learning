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

## 二、常用进阶用法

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

## 三、文件位置与同步说明

- **本地全局 Skill 指令**：`C:\Users\JuWei\.gemini\config\skills\paper-repro-coach\SKILL.md`
- **本地使用说明**：`C:\Users\JuWei\.gemini\config\skills\paper-repro-coach\README.md`
- **Notion 同步版本**：[AI 论文极简复现与代码陪练（Paper Repro Coach）](https://app.notion.com/p/42ff67b6c2c28194bacef52cd2e61758?pvs=204)

如需修改复现规范（例如新增评测指标或调整目录结构），直接编辑 `SKILL.md` 即可立即生效。
