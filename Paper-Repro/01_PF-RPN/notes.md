# 01_PF-RPN：Prompt-Free Universal Region Proposal Network (CVPR 2026)

- **论文**：[Prompt-Free Universal Region Proposal Network](https://arxiv.org/abs/2603.17554)（NJU & USTC, CVPR 2026）
- **官方开源仓库**：[tangqh03/PF-RPN](https://github.com/tangqh03/PF-RPN)（基于 MMDetection 3.3.0 + Grounding DINO Swin-B）
- **核心定位**：**无提示通用区域提议网络（Prompt-Free Universal RPN）**——去掉外部文本提示和语言编码器（BERT），用少量源域数据（5% COCO + 5% FSOD/ImageNet）微调后，在未见跨域场景（水下鱼类、工业缺陷、遥感、医疗等）上零样本生成高质量前景候选框（Proposals）。

---

## 1. 核心痛点与动机（Why）

- **旧方法的痛点**：
  1. **开放词表检测器（如 Grounding DINO / GLIP / YOLO-World）重度依赖外部文本 Prompt（类别名）**：部署到陌生领域（工业缺陷、水下生物、遥感目标）时，往往不知道目标叫什么，或专业术语不在预训练文本词表里，直接把所有类别换成固定词 `"object"`（Prompt-Free）又会导致视觉-文本对齐能力大幅退化。
  2. **传统两阶段查询选择（Top-K by `cls_score`）容易选中“高语义分但偏离目标中心”的边界碎片框**：导致跨领域场景下假阳性高、召回率（AR）受限。
- **本文一句话改动**：
  **彻底移除文本编码器（`rm_lang_embed=True`），用 3 个核心轻量机制改造 Grounding DINO**：
  1. **SIA（Sparse Image-Aware Adapter）**：用多尺度视觉特征通过稀疏 MoE 路由 + ContextDecoder，动态“自生成”随当前图像自适应的伪文本嵌入；
  2. **CSP（Cascade Self-Prompt）**：完全**无参数**，在多尺度特征图上循环做“余弦相似度阈值掩码平均池化”，迭代增强物体 Token；
  3. **CG-QS（Centerness-Guided Query Selection）**：新增轻量的 Centerness 分支并用 $\mathcal{L}_{ctr}$ 监督，筛选 Decoder Query 时 **一半按 Centerness 选、一半按去重后的 Cls Score 选**，优先锁定目标中心区域。

---

## 2. Tensor 形状流转图（Shape Contract）

> 下面左侧为**官方 Grounding DINO Swin-B 配置**（`D=256, Q=900, L=4`），括号内为本目录极简复现配置（`D=128, Q=32, L=4, H=W=128`）。

```text
Input Image:                     [B, 3, H, W]                 (Toy: [B, 3, 128, 128])
   │
   ▼  Backbone + ChannelMapper (4 个尺度的多级特征图)
Multi-Level Visual Feats:        [(B, D, H_l, W_l)]_{l=1..4}  (Toy: 16x16, 8x8, 4x4, 2x2)
   │  Flatten + Concat + Level/Pos Embed
   ▼
Memory (Flattened Visual):       [B, N_vis, D]                (Toy: N_vis = 256+64+16+4 = 340)
   │
   ├──► [1. SIA: Sparse Image-Aware Adapter]
   │      • 每层经共享 AttentionPool2d -> global [B, D] + local [B, D, H_l, W_l]
   │      • 拼成专家序列 expert_feat_l: [B, 1 + H_l*W_l, D]
   │      • Router(stack(global): [B, L, D]) -> router_weights: [B, L, 1]
   │      • Top-K (k=2) 选出最重要的 2 个尺度 -> Softmax 归一化权重 [B, k]
   │      • Learnable Embedding F^T: [1, 3, D] 经 ContextDecoder 与选中专家交叉注意力
   │      • 加权求和 -> pseudo_text_embeds: [B, 3, D]
   │
   ├──► [2. CSP: Cascade Self-Prompt] (完全无参数!)
   │      • 只取出中间的 "object" token: text_obj = pseudo_text_embeds[:, 1:2, :]  [B, 1, D]
   │      • 循环 iter_num=3 次 × 遍历 L=4 个尺度:
   │          cos_sim = norm(vis_l) @ norm(text_obj)^T        [B, N_l, 1]
   │          mask_f  = (clamp(cos_sim, 0, 1) > thr).float()  [B, N_l, 1]  (thr=0.3)
   │          text_obj = text_obj + MaskedAvgPool(vis_l, mask_f)
   │      • 写回索引 1 (需先 .clone() 防 autograd 原地修改报错) -> text_embeddings: [B, 3, D]
   │
   ▼  [Visual-Text Fusion Encoder] (视觉-文本双向交叉注意力 + 自注意力)
Encoded Memory & Text:           memory: [B, N_vis, D],  memory_text: [B, 3, D]
   │
   ▼  [3. CG-QS: Centerness-Guided Query Selection]
   │  • output_memory, output_proposals = gen_encoder_output_proposals(memory)
   │  • cls_score  = ContrastiveEmbed(output_memory, memory_text).max(-1).sigmoid()  [B, N_vis]
   │  • conf_score = ConfBranch(output_memory).squeeze(-1).sigmoid()                 [B, N_vis]
   │  • 取 Top-(Q//2) by conf_score + 去重后取 Top-(Q - Q//2) by cls_score -> [B, Q]
   │  • Gather topk_coords_unact -> .detach().sigmoid() 作为 Decoder 初始 reference_points [B, Q, 4]
   │
   ▼  [Transformer Decoder + Iterative Box Refinement] (N_dec 层)
Decoder Hidden States:           [N_dec, B, Q, D]
   │  每层预测 3 个分支:
   │  • all_cls_logits:  ContrastiveEmbed -> [N_dec, B, Q, 3]   (GT 正样本标签为 [0, 1, 0])
   │  • all_bbox_preds:  sigmoid(inverse_sigmoid(ref) + delta) -> [N_dec, B, Q, 4] (cx, cy, w, h)
   │  • all_conf_preds:  ConfBranch -> sigmoid -> [N_dec, B, Q, 1]
   │
   ▼  [Hungarian Matching + Multi-Task Loss]
Total Loss = 1.0 * L_cls(Focal) + 5.0 * L_bbox(L1) + 2.0 * L_iou(GIoU) + 5.0 * L_ctr(Centerness L1)
             (同时施加在 Encoder Two-Stage 输出 和 所有 Decoder 层输出上)
```

---

## 3. 核心“几十行 Diff”与官方源码里的隐藏工程细节

阅读官方源码 [`pf_rpn.py`](https://github.com/tangqh03/PF-RPN/blob/main/mmdet/models/detectors/pf_rpn.py) 与 [`grounding_dino_head.py`](https://github.com/tangqh03/PF-RPN/blob/main/mmdet/models/dense_heads/grounding_dino_head.py) 后，发现有 **6 个论文正文没明说、但极其关键的源码细节**：

1. **为什么 `num_pseudo_tokens = 3` 而不是 `1`？**
   - Grounding DINO 原本的文本输入是 `[CLS] object [SEP]`（长度 3）。为了无缝兼容预训练的 Grounding DINO Encoder/Decoder 权重，PF-RPN 保留了 3 个伪文本 Token，但把 `positive_map` 固定设为 `[0, 1, 0]`：**只有索引 `1` 代表 `"object"` 正类**，索引 `0` 和 `2` 充当起止占位符，CSP 也**只增强 `[:, 1:2, :]`**。
2. **CSP 中的防除零与防原地修改（Autograd 避坑）**：
   - `masked_count = mask_f.sum(dim=1, keepdim=True).clamp(min=1e-6)`：当某层特征图没有任何像素相似度超过阈值 `thr=0.3` 时，防止除以 `0` 产生 `NaN`。
   - `text_embeddings = pseudo_text_embeds.clone(); text_embeddings[:, 1:2, :] = enhanced`：必须先 `.clone()` 再切片赋值，否则 PyTorch 反向传播会报 in-place operation 错误。
3. **CG-QS 的“一半 Centerness + 一半去重 Cls”策略**：
   - 论文图示容易让人以为只是把两个分数相加再选 Top-K，但源码 `_select_score_guided_queries()` 实际上是：**先选 `Q // 2` 个 Centerness 最高的点，再从 Cls Top-Q 里过滤掉已选索引（`dup_mask`），补足剩下 `Q - Q // 2` 个点**，兼顾“高定位质量”和“高语义召回”。
4. **Reference Points 必须 `.detach()`**：
   - `topk_coords_unact = topk_coords_unact.detach()`：阻断 Decoder 参考框梯度直接回传到 Encoder 提议分支，这是 DINO/Deformable-DETR 稳定训练的经典技巧。
5. **Centerness Target 的计算在 `torch.no_grad()` 内，且只监督正样本**：
   - 先把匈牙利匹配后的正样本预测框中心 `(cx, cy)` 与对应 GT 四条边算距离 `l, t, r, b`，全部 `.clamp(min=0)`（若预测中心落在 GT 框外，则 `centerness_target = 0`），分母加 `1e-12` 防除零，最后只对正样本（`pos_mask`）算 L1 Loss。
6. **源码小勘误提醒**：
   - 官方 `grounding_dino_head.py` 的 `forward()` 已对 `conf_score` 做了一次 `.sigmoid()`，但推理 `_predict_by_feat_single()` 第 490 行又对 `conf_pred` 做了一次 `.sigmoid()`（双重 sigmoid 会压缩分数动态范围）。本极简复现 `reference/` 中已保持单次 sigmoid 的数学一致性，并在注释里注明了该差异。

---

## 4. 训练配方表（Training Recipe）

| 配置项 | 官方 PF-RPN (`pf-rpn_coco-imagenet.py`) | 本目录极简复现 (`reference/train.py`) |
| :--- | :--- | :--- |
| **Backbone & Neck** | Swin-B (384 预训练) + 4 层 ChannelMapper (`D=256`) | 4 层轻量 Conv-FPN + GroupNorm (`D=128`) |
| **预训练权重** | `groundingdino_swinb_cogcoor_mmdet.pth` | 支持随机初始化全量训 & 选择性微调演示 |
| **训练数据** | 5% COCO 2017 + 5% FSOD (ImageNet 衍生)，所有类别合并为单一类别 `'object'` | 合成多形状通用目标数据集（`128x128`），统一合并为单类 `'object'`，支持跨域测试集 |
| **优化器** | `AdamW(lr=1e-4, weight_decay=1e-4)` | `AdamW(lr=3e-4, weight_decay=1e-4)` |
| **梯度裁剪** | `clip_grad_norm_(max_norm=0.1)` | `clip_grad_norm_(max_norm=0.1)` |
| **微调策略（选择性冻结 + 分层学习率）** | `SelectiveFinetuneHook` + `paramwise_cfg`：`router`/`conf_branches` 1.0x，`meta_net`/`learnable_text` 0.1x，`backbone` 0.5x，`decoder` 0.0x (冻结) | `apply_selective_finetune()` + `build_param_groups()` 完整还原冻结与分层 LR 逻辑 |
| **Loss 权重** | `Focal(1.0) + L1(5.0) + GIoU(2.0) + Centerness L1(5.0)` | 完全一致：`1.0 / 5.0 / 2.0 / 5.0` |
| **核心超参** | `num_pseudo_tokens=3, topk=2, sp_thr=0.3, sp_iter_num=3, num_queries=900` | `num_pseudo_tokens=3, topk=2, sp_thr=0.3, sp_iter_num=3, num_queries=32` |

---

## 5. 消融实验与局限性（Ablation & Limitations）

- **主实验结果（CD-FSOD 跨域 6 数据集平均）**：
  - Grounding DINO（带真实类名 Prompt）：`AR100 = 52.9`
  - Grounding DINO（Prompt-Free，统一用 `"object"`）：`AR100 = 54.7`
  - **PF-RPN（本文完整版）**：`AR100 = 60.7` / `AR300 = 65.3` / `AR900 = 68.2`（大幅超越有 Prompt 和无 Prompt 的所有基线；ODinW13 上 `AR100 = 76.5`）。
- **模块消融趋势（逐项叠加均显著涨点）**：
  - Baseline (`~52.9`) → **+ SIA**（动态多尺度伪文本，涨点最大，约 `+4.9`）→ **+ CSP**（无参数级联自提示，继续挖掘遗漏目标，约 `+2.4`）→ **+ CG-QS**（中心度引导筛选，抑制边缘伪框，达到峰值 `60.7`）。
- **局限性与实操踩坑点**：
  1. **CSP 阈值 `sp_thr` 敏感**：若特征未对齐或初期随机初始化时余弦相似度普遍低于 `0.3`，Mask 全为 `0`，CSP 退化为恒等映射（所以官方依赖预训练 Grounding DINO 的良好初始视觉特征，且必须加 `clamp(min=1e-6)` 防 `NaN`）。
  2. **仅负责定位提议（Class-Agnostic RPN）**：输出全部是 `"object"`，实际业务落地做分类检测时，还需下游接一个分类器/CLIP/VLM 对提议框做二次识别。
  3. **极简复现说明（`[Simplification]`）**：官方 Encoder/Decoder 使用了 MMCV 的 CUDA 定制算子 `MultiScaleDeformableAttention`，本目录 `reference/model.py` 用**纯 PyTorch 标准多头注意力**替代，保证在 Windows CPU/GPU 零编译依赖即可秒级运行，同时 100% 保留了 PF-RPN 的三大核心创新模块（SIA / CSP / CG-QS）与完整 Loss。
