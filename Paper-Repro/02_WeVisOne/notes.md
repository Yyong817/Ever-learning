# 02_WeVisOne：WeVisOne-VL — Unified Visual Perception from Objects to Pixels

- **论文**：[WeVisOne-VL: Unified Visual Perception from Objects to Pixels](https://arxiv.org/abs/2610.31329)（Tencent WeChat Vision Team, 2026）
- **官方开源仓库**：[Tencent/WeVisOne-VL](https://github.com/Tencent/WeVisOne-VL)（基于 Qwen3-VL 2B/4B + 9.6M 轻量级像素解码器）
- **核心定位**：**从目标级到像素级的统一视觉感知 VLM**——用结构化 Next-Token Prediction（NTP）统一检测、指代定位、计数、指点、OCR，并通过在每个预测框后紧跟一个 `<OBJ>` Token 桥接 **9.6M 轻量像素解码器**，无需外挂 SAM 即可一站式输出二值分割掩码（Referring Segmentation）与全分辨率连续透明度抠图（Promptable Alpha Matting），同时支持对不存在目标输出 `None` 拒绝幻觉。

---

## 1. 核心痛点与动机（Why）

- **旧方法的痛点**：
  1. **通用 VLM 细粒度感知不稳**：擅长高层语义问答，但在密集框定位、精确计数、小目标识别以及“目标不存在时如实拒答”上极易幻觉或重复崩塌。
  2. **像素级感知依赖笨重外挂（如 LISA + SAM）**：传统视觉语言分割方案需要外挂独立的 SAM 图像编码器与解码器，重复编码图像、计算开销大，且难以从硬边缘二值分割（Mask）自然扩展到发丝/半透明边界的连续 Alpha Matting。
  3. **多粒度任务割裂**：检测、OCR、分割、抠图各自为政，训练阶段直接混训容易造成语言定位能力退化或解码器冷启动梯度破坏骨干网络。
- **本文一句话改动**：
  **在 Qwen3-VL 上引入 `<0>`~`<1000>` 归一化坐标 Token 与 `<OBJ>` 桥接 Token，并挂接一个仅 9.6M 参数的「视觉特征适配器 + 框引导可变形 Query 解码器 + 全画幅 S/4→S/2→S/1 Alpha 级联细化头」，配合「三阶段课程 SFT（含解码器预热与 1:1 交替训练）+ 冻结 VLM 抠图微调 + 混合任务 GRPO 强化学习」实现对象到像素的大一统。**

---

## 2. Tensor 形状流转图（Shape Contract）

> 左侧为**官方 WeVisOne-VL v1 配置**（`S=1024, d=192, d_mask=64, d_alpha=48, L=4, T=3, N_dec=6, H=8, K=4`），括号内为本目录极简 Toy 配置（`S=64, d=64, d_mask=32, d_alpha=24, L=4, T=2, N_dec=2, H=4, K=4`）。

```text
Input Image I:                   [B, 3, S, S]                  (Toy: [B, 3, 64, 64])
Input Text Tokens:               [B, L_seq]                    (含 <IMG>, 任务指令, <0>..<1000>, <OBJ>, <NONE>)
   │
   ▼  [1. VLM Backbone: ViT + Merger + Causal LLM]
   ├─► Pre-Merge ViT Feats {F_l}: 4 × [B, C_vis, H_p, W_p]     (官方层 [5,11,17,23]; Toy: 4 × [B, 64, 8, 8])
   ├─► Merged Visual Tokens:      [B, (H_p/2)*(W_p/2), D_llm]  (2×2 空间合并后注入 LLM)
   ├─► LLM Logits (for NTP):      [B, L_seq, Vocab]            (Shift 1 位计算 CrossEntropy, prompt 处 mask=-100)
   └─► Pre-Norm Hidden at <OBJ>:  t_seg: [Q, D_llm]            (官方 hook 在 final_norm 输入端!)
       Predicted/GT Boxes:        boxes01: [Q, 4]              (归一化 xyxy ∈ [0, 1])
   │
   ▼  [2. Visual Feature Adapter: SameScaleMSDAEncoder]  (Paper §3.2.1 Eq. 1-2)
   │  • 4 层各自 1×1 Conv + GroupNorm -> [1, d, H_p, W_p]
   │  • 逐层加 2D 正弦位置编码 P_2D + 可学习层级嵌入 e_l -> 展平拼接 src: [1, L*H_p*W_p, d]
   │  • T 层 SpatialConvEncoderLayer (3×3 DWConv -> GELU -> 1×1 PWConv -> LN -> FFN -> LN)
   ▼
Encoded Maps & Memory:           encoded: 4 × [1, d, H_p, W_p], memory: [1, L*H_p*W_p, d]
   │
   ├──► [3. Box-Guided Query Decoder: MaskQueryBuilder + DINOMaskDecoder]  (Paper §3.2.2)
   │      • Content Query:  q = LN(W_h · t_seg)                       [1, Q, d]
   │      • Position Query: p = LN(MLP(Fourier([x1, y1, log w, log h])))  [1, Q, d]
   │      • Reference Box:  r = xyxy_to_cxcywh(boxes01) 扩展到 L 层    [1, Q, L, 4]
   │      • N_dec 层: Self-Attn(q+p, q+p, q) -> MultiScaleDeformableAttn(q+p, r, memory) -> FFN
   │      ▼
   │    Refined Queries q_tilde:  [Q, d]
   │
   ├──► [4. Multi-Level Pixel Fusion: AdditivePixelFusion]  (Paper §3.2.3 Eq. 3-4)
   │      • SameScaleFPN (自顶向下 1×1 Lateral + 3×3 Conv+GN+GELU):      [1, d, H_p, W_p]
   │      • 2× PixelShuffleStage (4× 上采样) + Smooth + ResidualPixelShuffle(2×) -> [1, d_mask, S/2, S/2]
   │      • ShallowImageStem(I, stride=2) -> cnn_proj:                 [1, d_mask, S/2, S/2]
   │      • 逐元素相加 -> Pixel Feature P:                              [1, d_mask, S/2, S/2]
   │
   ▼  [5. Dynamic Mask Head: DynamicMaskPredictor]  (Paper §3.2.3 Eq. 5)
   │  • MLP(q_tilde) -> [k_i: [Q, d_mask], beta_i: [Q]]
   │  • einsum("qc,chw->qhw", k, P[0]) + beta[:, None, None]
   ▼
Coarse Mask Logits M^(0):        [Q, S/2, S/2]                 (Toy: [Q, 32, 32])
   │
   ▼  [6. Coarse-to-Fine Refinement: FullCanvasAlphaCascadeHead]  (Paper §3.2.3 Eq. 6-8)
   │  • Stage S/4: concat(P_s4, RGB_s4, M^(0)_s4) -> 1×1 -> FiLM(q_tilde) -> ResBlocks -> Δ_s4
   │               logits_s4 = M^(0)_s4 + Δ_s4                         [Q, S/4, S/4]
   │  • Stage S/2: concat(Up(F_s4), P_s2, RGB_s2, M^(0), σ(logits_s4)_s2) -> FiLM -> ResBlocks -> Δ_s2
   │               logits_s2 (aux) = M^(0) + Δ_s2                      [Q, S/2, S/2]
   │  • Stage S/1: concat(Up(F_s2), P_s1, RGB_s1, σ(logits_s2)_s1) -> FiLM -> ResBlocks -> Δ_s1
   │               logits_s1 (final) = Interp(logits_s2) + Δ_s1        [Q, S, S]
   ▼
Outputs & Losses:
   • 分割监督 (Eq. 9):  L_seg = mean_{s1, s2, coarse}(20 * L_focal + L_dice)
   • 联合 SFT (Eq. 10): L_joint = L_NTP + 10 * L_seg
   • 抠图微调 (Eq. 11): L_mat = 200 * L_l1 + 5 * L_grad + 50 * L_lap + L_hard  (作用在 σ(logits_s1))
```

---

## 3. 核心“几十行 Diff”与官方源码里的隐藏工程细节

拆解官方仓库 [`mask_decoder.py`](https://github.com/Tencent/WeVisOne-VL/blob/main/wevisone_vl/mask_decoder.py)、[`msda.py`](https://github.com/Tencent/WeVisOne-VL/blob/main/wevisone_vl/msda.py)、[`losses.py`](https://github.com/Tencent/WeVisOne-VL/blob/main/training/sft/losses.py) 和 [`model.py`](https://github.com/Tencent/WeVisOne-VL/blob/main/training/sft/model.py) 后，提炼出 **8 个论文正文未明说、但官方代码里极其关键的工程细节**：

1. **Box 傅里叶编码不是直接编 `[x1, y1, x2, y2]`，而是对宽高做了对数缩放**（`BoxFourierEncoder`）：
   - 官方先计算 `encoded_w = 0.2 * log(clamp_min(x2 - x1, 1e-6)) + 0.5`、`encoded_h = 0.2 * log(clamp_min(y2 - y1, 1e-6)) + 0.5`，再用 `2^k` 频率的 1D Fourier PE 编码 `[x1, y1, encoded_w, encoded_h]`，最后 Content 和 Position 各自过一个独立的 `LayerNorm`。
2. **`<OBJ>` 特征取自 LLM `final_norm` 的输入，而非最后一层输出**（`FinalHiddenCapture`）：
   - 官方通过 `norm.register_forward_pre_hook` 捕获 `final_norm` 的输入张量。官方注释明确解释：若直接 hook 最后一个 Decoder Layer，在启用重入式梯度检查点（reentrant gradient checkpointing）时会丢失 autograd 计算图历史！
3. **像素解码器强制 FP32 执行，禁用混合精度**（`WeVisOneMaskDecoder.forward`）：
   - 尽管 VLM 骨干在 BF16 下训练，像素解码器通过 `torch.autocast(..., enabled=False)` 强制在 FP32 下运行（尤其是 `F.grid_sample` 与小数值残差累加），防止半精度下双线性采样和 Alpha 连续梯度下溢。
4. **多尺度可变形注意力（MSDA）的星形放射状偏置初始化**（`msda.py`）：
   - `sampling_offsets.weight` 零初始化，而 `sampling_offsets.bias` 被初始化为按 `num_heads` 个角度均匀分布在单位正方形边界上、并按 `1..num_points` 向外辐射的网格；`attention_weights` 权重与偏置全零初始化，使初始注意力在所有采样点上均匀分布。
5. **两处“零初始化残差”保证级联细化平稳起步**：
   - `ResidualPixelShuffleStage`：`base = bilinear_2x(x) + PixelShuffle(zero_init_conv(x))`；
   - `FullCanvasAlphaCascadeHead` 的三个输出头 `output_s4 / output_s2 / output_s1` 全部 `nn.init.zeros_`！这样训练初始时刻，级联头严格退化为恒等映射（`logits_s1 == Interp(coarse_logits)`），不会破坏已经预热好的粗掩码。
6. **FiLM 调制的 `0.1` 阻尼系数**（`FullCanvasAlphaCascadeHead._condition`）：
   - 论文 Eq. (7) 写的是 `(1 + tanh(γ)) ⊙ U + δ`，但官方源码实际实现为 `feature * (1.0 + 0.1 * scale.tanh()) + 0.1 * bias`！加上 `0.1` 阻尼后，Query 调制更加温和稳定，避免特征幅值剧烈震荡。
7. **级联头内“概率输入、Logit 空间残差相加”**：
   - 上一阶段传入下一阶段卷积编码器的是 `previous.sigmoid()`（值域 `[0, 1]`，与 RGB 尺度匹配），而最终输出是直接在 Logit 空间做残差加法 `logits_s1 = previous_s1 + delta_s1`，避免 `sigmoid` 饱和区梯度消失。
8. **多尺度联合分割 Loss 与 DDP 零梯度占位技巧**：
   - 官方 `mask_loss` 同时对 `mask_logits (S/1)`、`mask_logits_aux (S/2)`、`mask_logits_coarse (S/2)` 三个输出计算 `20 * Focal + Dice` 再取均值，并用 `mode="area"` 缩放 GT Mask；
   - 在不含掩码的纯文本 Batch 上，官方加上 `unused = sum(p.sum() for p in mask_decoder.parameters()) * 0.0` 到 `loss_text` 中，保证 DDP/ZeRO-2 下每个 rank 的解码器参数都参与反向图构建而不报 unused parameter 错误。

---

## 4. 训练配方表（Training Recipe）

原论文采用 **三阶段课程 SFT + 像素解码器专项微调 + 混合任务 GRPO 强化学习**（数据规模约 1 亿级图像，128~160 GPU，AdamW + Cosine Decay + BF16）：

| 训练阶段 | 可训练模块 | 冻结模块 | 学习率 (LR) | Loss 组合 | 关键工程 Trick |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SFT-S1: Task Alignment** | LLM | ViT, Merger, Decoder(未激活) | LLM: `2e-5` | $\mathcal{L}_{\text{NTP}}$ | 16~512 visual tokens, max_len=4096；每类框/点数 ≤50 防早期重复崩塌；学会对缺失目标输出 `None` |
| **SFT-S2: Res & Density Scaling** | ViT + Merger + LLM | Decoder(未激活) | LLM/Merger: `5e-6`, ViT: `5e-7` | $\mathcal{L}_{\text{NTP}}$ | 提升至 1,960 visual tokens, max_len=8192；单回复最多 500 框适配密集检测 |
| **SFT-S3a: Decoder Warm-up** | VLM + 随机初始化 Decoder | 无 | Decoder: `1e-6` (100K steps) | $\mathcal{L}_{\text{seg}} = 20\mathcal{L}_{\text{focal}} + \mathcal{L}_{\text{dice}}$ | **关键 Trick**：预热完后**丢弃 VLM 权重变动，只保留 Decoder 与 `<OBJ>` Embedding** 接回 SFT-S2 权重，防止冷启动大梯度破坏定位能力！ |
| **SFT-S3b: Joint Token-Pixel** | VLM(LLM 用 LoRA `r=128, α=256`, Embed/Head 全参) + Decoder | 无 | VLM: `5e-6`, Decoder: `1e-5` | $\mathcal{L}_{\text{joint}} = \mathcal{L}_{\text{NTP}} + 10\mathcal{L}_{\text{seg}}$ | NTP 与分割任务 **1:1 交替训练**；每条 packed sequence 随机采样 24 个 `<OBJ>` 送入解码器 |
| **Matting Fine-Tuning** | Pixel Decoder (含 Refine) | **整个 VLM 冻结** | Decoder: `5e-7`, Refine 分支: `2.5e-6` (**5×**) | $\mathcal{L}_{\text{mat}} = 200\mathcal{L}_{l1} + 5\mathcal{L}_{\text{grad}} + 50\mathcal{L}_{\text{lap}} + \mathcal{L}_{\text{hard}}$ | 1024×1024 输出，100K steps，WD=0.05，grad_clip=5.0；精细化半透明边缘与发丝 |
| **Mixed-Task RL (GRPO)** | LLM | ViT, Merger, Decoder | LLM: `1e-6` (G=8 rollouts) | GRPO + Grounding Reward (Eq. 13) | 先用不确定性分数 $U(x)=4\mu_x(1-\mu_x)\sigma_x$ 筛出 178K 中等难度样本；用 $\text{IoU}^3$ 放大高 IoU 区分度；分割/抠图 RL 也只用框奖励且强制 `<OBJ>` 紧跟框后 |

---

## 5. 消融结论与局限性（Ablation & Limitations）

- **真正涨点的核心设计**：
  1. **专用坐标 Token (`<0>`~`<1000>`) + 结构化输出**：比纯数字文本 Token 显著缩短序列长度，使 500 框密集检测和长文本 OCR 在 8K 上下文内可行。
  2. **三阶段课程 + 预热后回退 VLM 权重**：先立规矩（S1 限密度防重复崩塌）→ 再扩分辨率与密度（S2）→ 预热解码器后只留 Decoder+`<OBJ>` 再 1:1 交替联训（S3），避免像素梯度冲垮文本定位。
  3. **全画幅 S/4→S/2→S/1 Alpha 级联 + 冻结 VLM 抠图微调**：在保留全部对象级能力零退化的前提下，把粗分割无缝升级为高分辨率连续 Alpha Matte。
  4. **不确定性筛选 + $\text{IoU}^3$ GRPO**：直接优化整句 Hungarian 匹配后的集合定位质量与缺失目标拒答率，弥补了 NTP 逐 Token 似然与集合评估指标之间的鸿沟。
- **论文明确指出的局限性与踩坑点**：
  1. **通用对话能力权衡**：由于聚焦基础视觉感知，通用多模态问答数据占比有限，相对基座 Qwen3-VL 可能损失部分通用聊天能力。
  2. **无显式 CoT 推理**：为保证推理效率直接输出结构化结果，面对需要复杂多步推理或含糊不清的真实人类意图指令时表现受限。
  3. **单轮预测局限**：目前仅支持单轮输入输出，尚未接入多轮 Agent 工具调用来迭代修正感知结果。
  4. **工程复现易踩坑点**：
     - 忘记对 `labels` 做 1 位右移或未把 Prompt 区域设为 `-100`，导致 NTP Loss 虚高且学不会按指令输出；
     - 忘记对 `FullCanvasAlphaCascadeHead` 的三个输出卷积层做零初始化，导致初期级联残差噪声直接淹没 `coarse_logits`；
     - 在 `matting_ft` 阶段忘记冻结 VLM 或未给 `highres_refine` 设置更高的差异化学习率，导致收敛极慢或破坏 `<OBJ>` 语义空间。
