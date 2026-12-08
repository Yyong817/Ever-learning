# 03_valen_decision_2b：Valen-Decision-1.5-2B 纯 PyTorch 精简复现（模式四）

- **开源仓库**：[Valen-Team/Valen](https://github.com/Valen-Team/Valen)
- **官方权重**：`Valen-Team/Valen-Decision-1.5-2B`（本地 `checkpoint/Valen-Decision-1.5-2B/`）
- **底座架构**：`Qwen3.5-2B`（Hybrid Vision-Language Model：24 层 ViT + 18 层 GatedDeltaNet 线性注意力 + 6 层 Full Attention）

---

## 1. 项目定位与核心改动

**Valen-Decision-1.5-2B** 是面向文本、图像、视频的 **System One 单次前向结构化决策与定位模型**：
一次前向传播（`output_tokens = 0`，无自回归解码）即可同时返回：
- `predicate`（布尔判断概率）
- `choice`（多选概率分布与置信度）
- `score`（有序打分期望值与置信度）
- `bbox`（归一化 `[x1, y1, x2, y2]` 目标定位框、中心点与置信度）

相比通用底座 **Qwen3.5-2B**，Valen-Decision-1.5 的 3 项核心改动（以官方源码为准）：
1. **Shared-State 编译器（`compiler.py :: Compiler._compile_shared`）**：
   - 将输入内容（文本/图片）编译为共享前缀 `context_span = (0, base_length)`；
   - 将所有题目的题面与候选描述拼接在前缀之后，并在 `<|im_start|>assistant\n` 后为每道题放置一个 `Question i Decision:` 读出位置；
   - 记录每个 token 的 `segments` ID（`-1=前缀, 0=公共胶水, 1..Q=各题分块`）。
2. **分块双向 Full-Attention 掩码（`block_attention.py :: segment_mask`，默认 `bbox_blocks`）**：
   - **18 层 GatedDeltaNet 线性注意力层保持因果**；
   - **6 层 Full-Attention 层（第 3, 7, 11, 15, 19, 23 层）切换为 `bbox_blocks`**：
     - 前缀 `[0, p)` 内部双向、且永远看不到题目区；
     - 所有非 `bbox` 决策题合并为块 `1`（彼此共享可见 + 看到前缀和胶水 token）；
     - 每道 `bbox` 定位题独占独立块（仅看到前缀、胶水 token 和本题自身，互不干扰）。
3. **FP32 双决策头（`heads.py :: MixerHead` + `grounding.py :: GroundingHead`）**：
   - 底座保持 **BF16**，两个头部严格保持 **FP32**（`modeling_valen.py :: _keep_in_fp32_modules_strict`）：
   - **`MixerHead`**：对每个候选提取 4 个角色向量 `[mean(context), mean(instruction), mean(candidate), hidden[decision_pos]]`，经 `LayerNorm → Linear(2048→256) + roles` 后通过 2 层 MLP-Mixer（仅在 4 角色间混合、不跨候选行混合），最后读取角色 `#2`（candidate）输出标量 logit。
   - **`GroundingHead`**：FCOS 风格视觉 token 定位头。用 `decision` 向量与所有图像 token 做缩放点积得到每个视觉格点的分类 logits；同时用 `sigmoid(gate(d))` 门控调制视觉 key 回归四边距离 `softplus(...) + 0.5`（以格点为单位），取最高概率格点的回归框作为预测框，框内格点概率之和作为置信度。

---

## 2. Tensor 形状流转（Shape Contract）

```text
[图像输入 (H, W, 3)]
  └─ smart_resize (32 倍数, [65536, 1638400]) → bicubic → normalize([-1, 1]) → T=2 拷贝 & 2x2 块重排
     → pixel_values: [N_patch, 1536], image_grid_thw: [1, 3] (1, grid_h, grid_w)
  └─ VisionEncoder (Conv3d + 48x48 双线性位置插值 + 2D Axial RoPE + 24x VisionBlock + 2x2 PatchMerger)
     → image_embeds: [N_img, 2048]  (其中 N_img = (grid_h//2) * (grid_w//2))

[文本 + <|image_pad|> × N_img + 共享题目后缀]
  └─ input_ids: [1, L] → embed_tokens → masked_scatter(image_embeds) → inputs_embeds: [1, L, 2048] (BF16)
  └─ 3D MRoPE position_ids: [3, 1, L] (Interleaved section [11, 11, 10], partial_rotary_factor=0.25 → 64/256 维旋转)
  └─ 24 层 Hybrid Decoder:
     ├─ 18x GatedDeltaNet (in_proj_qkv/z/a/b → Causal Conv1d+SiLU → Chunk Gated Delta Rule → GatedRMSNorm → out_proj)
     └─  6x FullAttention (q_proj 2x 拆 (q, gate) → ZeroCentered QK-Norm → Partial MRoPE → SDPA(bbox_blocks) → *sigmoid(gate) → o_proj)
  └─ ZeroCenteredRMSNorm → hidden: [1, L, 2048] (BF16)

[决策题分支 (predicate / choice / score)]
  └─ role_features: [K, 4, 2048] (FP32) → MixerHead → logits: [K] → softmax / 期望分数

[定位题分支 (bbox)]
  └─ decision: [2048], img_tokens: [N_img, 2048] (FP32)
  └─ GroundingHead → logits: [N_img], boxes: [N_img, 4] ∈ [0, 1] → decode() → {bbox, point, confidence}
```

---

## 3. 相比官方仓库的精简剥离清单

| 剥离项 | 说明 |
| :--- | :--- |
| `transformers` / `AutoModel` / `AutoProcessor` / `tokenizers` / `safetensors` | 全部替换为纯 PyTorch + Python 标准库（`mmap` 读 `.safetensors`、`regex` 纯 Python BPE Tokenizer、`PIL`+`numpy` 图像预处理） |
| `flash_attn` / `fla` 第三方 CUDA Kernel | 替换为纯 PyTorch `F.scaled_dot_product_attention` 与 `torch.linalg.solve_triangular` 分块 GatedDeltaNet（数学完全等价） |
| 训练/微调、vLLM/SGLang Serving、FSDP/DDP、KV Cache 增量解码 | 聚焦单次前向推理（Valen `output_tokens=0` 无需 KV Cache） |
| 历史兼容头（`DecisionHead`/`MLPHead`/`RoleMLPHead`）与旧 `question` 执行模式 | 仅保留 Valen-Decision-1.5-2B 实际使用的 `MixerHead`、`GroundingHead` 与 `shared_state` 模式 |

---

## 4. 关键工程细节（Qwen3.5 与 Valen 对齐要点）

- **Zero-Centered RMSNorm（极易踩坑）**：Qwen3.5 主干所有 `input_layernorm`、`post_attention_layernorm`、`norm`、`q_norm`、`k_norm` 均为 `norm(x.float()) * (1.0 + weight.float())`；但 `GatedDeltaNet.norm` 是标准 one-centered `weight * norm(x).to(dtype) * silu(gate.float())`。
- **Full Attention Output Gate**：`q_proj` 输出 `[B, L, H_q, head_dim * 2]`，拆分为 `(q, gate)`，注意力输出乘 `sigmoid(gate)` 后再进 `o_proj`。
- **Interleaved Partial MRoPE**：`head_dim=256` 仅前 64 维做旋转，32 个频率位按 `T` 为底、`H` 写 `1,4,7,...,31`、`W` 写 `2,5,8,...,29` 交错排布。
- **权重加载零映射（`strict=True`）**：本复现模块命名与官方 `model.safetensors`（共 668 个张量）100% 1:1 对齐（`backbone.visual.*`、`backbone.language_model.*`、`head.*`、`grounding.*`），通过 `weights.py` 逐张量校验形状与完整性，BF16 底座与 FP32 头部精度严格保持一致。
