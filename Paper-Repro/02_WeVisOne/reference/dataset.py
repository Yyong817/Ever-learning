"""
02_WeVisOne 极简复现 —— 统一多任务视觉感知数据集与结构化 Tokenizer (dataset.py)

对应论文：WeVisOne-VL: Unified Visual Perception from Objects to Pixels (arXiv:2610.31329)
对应章节：Section 3.1 (Task Formulation) & Section 4.1 (Curriculum SFT)
参考官方源码：training/sft/data.py & wevisone_vl/prompts.py

核心学习点：
1. 专用归一化坐标 Token `<0>` ~ `<1000>`（Paper §3.1），把检测/定位/分割/抠图统一为结构化 NTP；
2. 像素任务在 `[x0, y0, x1, y1]` 后紧跟 `<OBJ>` Token 作为像素解码器的触发桥接；
3. 缺失目标（Negative Sample）直接输出 `<NONE>`，防止 VLM 幻觉；
4. SFT 的 Label Masking：Prompt 与 `<IMG>` 占位区全部置为 `ignore_index = -100`，只监督回复部分；
5. 同一份可控合成数据同时产出：二值分割掩码（hard mask）与连续透明度抠图（soft alpha matte）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


# =============================================================================
# 1. 极简结构化词表与 Tokenizer（对应 Paper §3.1: <0>..<1000> 与 <OBJ>）
# =============================================================================
class UnifiedPerceptionTokenizer:
    """WeVisOne-VL 风格极简词表。

    词表组成：
    - 特殊控制符：<PAD>, <BOS>, <EOS>, <IMG>, <BOX>, </BOX>, <OBJ>, <NONE>, :
    - 任务关键词：det, seg, mat
    - 物体类别名：circle, square, ring
    - 专用归一化坐标 Token：<0> ~ <1000>（共 1001 个，与论文 Section 3.1 完全一致）
    """

    CLASSES = ("circle", "square", "ring")
    TASKS = ("det", "seg", "mat")

    def __init__(self, coord_bins: int = 1000) -> None:
        self.coord_bins = int(coord_bins)
        base_tokens = [
            "<PAD>",
            "<BOS>",
            "<EOS>",
            "<IMG>",
            "<BOX>",
            "</BOX>",
            "<OBJ>",
            "<NONE>",
            ":",
            *self.TASKS,
            *self.CLASSES,
        ]
        coord_tokens = [f"<{i}>" for i in range(self.coord_bins + 1)]
        self.id_to_token: List[str] = base_tokens + coord_tokens
        self.token_to_id: Dict[str, int] = {
            tok: idx for idx, tok in enumerate(self.id_to_token)
        }

        self.pad_id = self.token_to_id["<PAD>"]
        self.bos_id = self.token_to_id["<BOS>"]
        self.eos_id = self.token_to_id["<EOS>"]
        self.img_id = self.token_to_id["<IMG>"]
        self.box_start_id = self.token_to_id["<BOX>"]
        self.box_end_id = self.token_to_id["</BOX>"]
        self.obj_id = self.token_to_id["<OBJ>"]
        self.none_id = self.token_to_id["<NONE>"]
        self.colon_id = self.token_to_id[":"]

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def quantize_coord(self, val01: float) -> int:
        """将 [0, 1] 归一化坐标量化为 <0>..<{coord_bins}> 对应的 token_id。"""
        idx = int(round(float(np.clip(val01, 0.0, 1.0)) * self.coord_bins))
        return self.token_to_id[f"<{idx}>"]

    def dequantize_token(self, token_id: int) -> Optional[float]:
        """将坐标 token_id 还原为 [0, 1] 浮点数；非坐标 token 返回 None。"""
        tok = self.id_to_token[int(token_id)]
        if tok.startswith("<") and tok.endswith(">") and tok[1:-1].isdigit():
            return float(int(tok[1:-1])) / float(self.coord_bins)
        return None

    def encode_sample(
        self,
        task: str,
        query_class: str,
        num_visual_tokens: int,
        boxes_xyxy: np.ndarray,
        include_obj_token: bool,
    ) -> Tuple[List[int], List[int], List[int]]:
        """构造单条样本的 (input_ids, labels, obj_positions)。

        序列结构（Paper §3.1 Figure 3）：
        - Prompt 部分（不计算 NTP Loss，labels 全为 -100）：
            <BOS> [<IMG> * N_v] <task> <query_class> :
        - Response 部分（计算 NTP Loss）：
            - 若有目标：
              对每个框：[ <BOX> <x0> <y0> <x1> <y1> (<OBJ> if pixel task) </BOX> ] + <EOS>
            - 若无目标（Negative Rejection）：
              <NONE> <EOS>

        关键细节：
        - 为什么 Prompt 的 labels 必须设为 -100？
          因为 SFT 只希望模型学会“给定图像+指令后生成结构化答案”，如果不 mask 掉
          Prompt 和 <IMG> 占位符，CrossEntropy 会强迫模型去预测视觉占位符和提问文本，
          严重干扰定位与拒答能力。
        """
        prompt_ids = (
            [self.bos_id]
            + [self.img_id] * num_visual_tokens
            + [self.token_to_id[task], self.token_to_id[query_class], self.colon_id]
        )

        response_ids: List[int] = []
        obj_positions: List[int] = []
        if len(boxes_xyxy) == 0:
            # Paper §3.1: 目标不存在时输出 None（Robust Rejection）
            response_ids.append(self.none_id)
        else:
            for box in boxes_xyxy:
                x0, y0, x1, y1 = box.tolist()
                response_ids.extend(
                    [
                        self.box_start_id,
                        self.quantize_coord(x0),
                        self.quantize_coord(y0),
                        self.quantize_coord(x1),
                        self.quantize_coord(y1),
                    ]
                )
                if include_obj_token:
                    # 记录 <OBJ> 在完整序列 input_ids 中的绝对下标，供像素解码器提取隐藏态
                    obj_pos = len(prompt_ids) + len(response_ids)
                    obj_positions.append(obj_pos)
                    response_ids.append(self.obj_id)
                response_ids.append(self.box_end_id)
        response_ids.append(self.eos_id)

        input_ids = prompt_ids + response_ids
        # Prompt 区域全部填 -100（PyTorch CrossEntropyLoss 默认 ignore_index）
        labels = [-100] * len(prompt_ids) + response_ids
        return input_ids, labels, obj_positions

    def decode_ids(self, ids: List[int]) -> str:
        return " ".join(self.id_to_token[int(i)] for i in ids if int(i) != self.pad_id)

    def parse_response_boxes(self, ids: List[int]) -> Tuple[bool, np.ndarray, List[int]]:
        """从生成序列中解析：是否为负样本(is_none)、预测框 [Q, 4]、以及 <OBJ> 下标。"""
        if self.colon_id in ids:
            start = ids.index(self.colon_id) + 1
        else:
            start = 0

        resp = ids[start:]
        if len(resp) > 0 and resp[0] == self.none_id:
            return True, np.zeros((0, 4), dtype=np.float32), []

        boxes: List[List[float]] = []
        obj_positions: List[int] = []
        i = start
        while i < len(ids):
            if ids[i] == self.eos_id:
                break
            if ids[i] == self.box_start_id and i + 4 < len(ids):
                coords = [self.dequantize_token(ids[i + k]) for k in range(1, 5)]
                if all(c is not None for c in coords):
                    x0, y0, x1, y1 = [float(c) for c in coords]  # type: ignore[arg-type]
                    # 保证 x1 > x0, y1 > y0，防止退化框导致除零
                    x0, x1 = min(x0, x1), max(x0, x1)
                    y0, y1 = min(y0, y1), max(y0, y1)
                    boxes.append([x0, y0, max(x1, x0 + 1e-3), max(y1, y0 + 1e-3)])
                    if i + 5 < len(ids) and ids[i + 5] == self.obj_id:
                        obj_positions.append(i + 5)
                    i += 5
                    continue
            i += 1
        if len(boxes) == 0:
            return False, np.zeros((0, 4), dtype=np.float32), []
        return False, np.asarray(boxes, dtype=np.float32), obj_positions


# =============================================================================
# 2. 可控合成图像、二值分割掩码与连续 Alpha Matte 生成器
# =============================================================================
@dataclass
class SyntheticObject:
    cls_name: str
    box_xyxy: np.ndarray  # [4] 归一化 [x0, y0, x1, y1]
    binary_mask: np.ndarray  # [S, S] float32 in {0.0, 1.0}
    alpha_matte: np.ndarray  # [S, S] float32 in [0.0, 1.0] (带羽化半透明过渡边缘)


def _render_scene(
    image_size: int, rng: np.random.Generator
) -> Tuple[np.ndarray, List[SyntheticObject]]:
    """纯 NumPy 合成带柔和渐变背景 + 1~2 个可区分前景目标的图像。

    设计用意：
    - 同时产出硬边缘 `binary_mask`（用于 Referring Segmentation）与带半透明羽化边缘的
      `alpha_matte`（用于 Promptable Alpha Matting），模拟真实发丝/光晕/玻璃边界；
    - 像素合成严格遵循 Image Matting 物理成像公式：
      I = alpha * F + (1 - alpha) * B
    """
    s = image_size
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)  # [S, S], [S, S]
    yn = yy / float(s)
    xn = xx / float(s)

    # 低对比度柔和渐变背景，避免掩盖前景颜色特征
    bg_c0 = rng.uniform(0.05, 0.22, size=(3, 1, 1)).astype(np.float32)
    bg_c1 = rng.uniform(0.08, 0.28, size=(3, 1, 1)).astype(np.float32)
    grad = (0.5 * xn + 0.5 * yn)[None, :, :]  # [1, S, S]
    canvas = bg_c0 * (1.0 - grad) + bg_c1 * grad  # [3, S, S]

    # 3 类目标拥有可区分的形状 + 主色调，便于极小模型在数十步内学出语义指代
    class_palette = {
        "circle": np.array([0.92, 0.25, 0.25], dtype=np.float32),  # 红色羽化圆
        "square": np.array([0.22, 0.85, 0.35], dtype=np.float32),  # 绿色圆角方
        "ring": np.array([0.25, 0.55, 0.95], dtype=np.float32),    # 蓝色镂空环（含细结构）
    }

    num_objs = int(rng.integers(1, 3))  # 每张图 1~2 个目标
    chosen_classes = rng.choice(
        list(class_palette.keys()), size=num_objs, replace=False
    ).tolist()

    objects: List[SyntheticObject] = []
    # 将画布分为左右/随机区域，减少目标严重重叠
    x_slots = [(0.26, 0.42), (0.58, 0.74)] if num_objs == 2 else [(0.28, 0.72)]
    rng.shuffle(x_slots)

    for cls_name, (x_lo, x_hi) in zip(chosen_classes, x_slots):
        cx = float(rng.uniform(x_lo, x_hi))
        cy = float(rng.uniform(0.28, 0.72))
        radius = float(rng.uniform(0.13, 0.20))
        feather = float(rng.uniform(0.035, 0.055))  # 半透明羽化带宽

        if cls_name == "circle":
            dist = np.sqrt((xn - cx) ** 2 + (yn - cy) ** 2)
            # 连续 Alpha：内部 1.0，过渡带平滑衰减到 0.0
            alpha = np.clip((radius + feather - dist) / (2.0 * feather), 0.0, 1.0)
        elif cls_name == "square":
            dist = np.maximum(np.abs(xn - cx), np.abs(yn - cy))
            alpha = np.clip((radius + feather - dist) / (2.0 * feather), 0.0, 1.0)
        else:  # "ring" —— 镂空细环，专门考验高分辨率级联细化与梯度/拉普拉斯损失
            dist = np.sqrt((xn - cx) ** 2 + (yn - cy) ** 2)
            outer = np.clip((radius + feather - dist) / (2.0 * feather), 0.0, 1.0)
            inner_r = radius * 0.48
            inner = np.clip((dist - (inner_r - feather * 0.7)) / (1.4 * feather), 0.0, 1.0)
            alpha = np.clip(outer * inner, 0.0, 1.0)

        binary = (alpha >= 0.5).astype(np.float32)  # [S, S]
        ys, xs = np.where(alpha > 0.05)
        if len(xs) == 0:
            continue
        x0 = float(xs.min()) / float(s)
        y0 = float(ys.min()) / float(s)
        x1 = float(xs.max() + 1) / float(s)
        y1 = float(ys.max() + 1) / float(s)
        box = np.array([x0, y0, x1, y1], dtype=np.float32)  # [4]

        # 轻微颜色抖动 + Matting 合成公式 I = alpha * F + (1 - alpha) * B
        jitter = rng.uniform(-0.08, 0.08, size=(3,)).astype(np.float32)
        fg_color = np.clip(class_palette[cls_name] + jitter, 0.0, 1.0)[:, None, None]  # [3, 1, 1]
        canvas = alpha[None, :, :] * fg_color + (1.0 - alpha[None, :, :]) * canvas

        objects.append(
            SyntheticObject(
                cls_name=cls_name,
                box_xyxy=box,
                binary_mask=binary,
                alpha_matte=alpha.astype(np.float32),
            )
        )

    # 添加微弱传感器噪声，增强鲁棒性
    noise = rng.normal(0.0, 0.012, size=canvas.shape).astype(np.float32)
    image = np.clip(canvas + noise, 0.0, 1.0)  # [3, S, S]
    return image, objects


# =============================================================================
# 3. PyTorch Dataset 与 Collate 函数
# =============================================================================
class WeVisOneToyDataset(Dataset):
    """可控多任务视觉感知 Toy 数据集。

    支持按课程阶段过滤任务模式（mode）：
    - "sft_s1":       纯 NTP 任务（det + seg 文本格式 + negative 拒答），不激活像素解码器
    - "sft_s3_joint": 1:1 交替混合纯 NTP 样本（det/negative）与像素分割样本（seg + binary_mask）
    - "matting_ft":   纯抠图微调样本（mat + 连续 alpha_matte）
    - "eval_all":     同时包含 seg、mat、negative，用于 test.py 全面评估
    """

    def __init__(
        self,
        num_samples: int = 128,
        image_size: int = 64,
        patch_size: int = 8,
        spatial_merge_size: int = 2,
        mode: str = "sft_s3_joint",
        seed: int = 42,
        tokenizer: Optional[UnifiedPerceptionTokenizer] = None,
    ) -> None:
        super().__init__()
        self.num_samples = int(num_samples)
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.spatial_merge_size = int(spatial_merge_size)
        self.mode = str(mode)
        self.seed = int(seed)
        self.tokenizer = tokenizer or UnifiedPerceptionTokenizer()

        # Pre-merge 网格 (H_p, W_p) 与 2x2 合并后送入 LLM 的视觉 Token 数
        self.grid_h = self.image_size // self.patch_size
        self.grid_w = self.image_size // self.patch_size
        self.num_visual_tokens = (self.grid_h // self.spatial_merge_size) * (
            self.grid_w // self.spatial_merge_size
        )

        # 预先确定每条样本的任务类型，保证可复现与均衡
        self.samples: List[Dict[str, Any]] = self._build_all_samples()

    def _build_all_samples(self) -> List[Dict[str, Any]]:
        rng = np.random.default_rng(self.seed)
        all_classes = list(self.tokenizer.CLASSES)
        samples: List[Dict[str, Any]] = []

        for idx in range(self.num_samples):
            image, objects = _render_scene(self.image_size, rng)
            present_classes = {obj.cls_name for obj in objects}
            absent_classes = [c for c in all_classes if c not in present_classes]

            # 根据课程阶段决定当前样本的任务与正负属性
            if self.mode == "sft_s1":
                # 约 20% 负样本（训练 Robust Rejection），其余为 det/seg 文本对齐
                is_neg = (idx % 5 == 0) and len(absent_classes) > 0
                task = "det" if idx % 2 == 0 else "seg"
                has_pixel_gt = False  # SFT-S1 只做 NTP，不启用像素解码器
            elif self.mode == "sft_s3_joint":
                # Paper §4.1: 1:1 交替 NTP 任务与像素分割任务
                if idx % 2 == 0:
                    is_neg = (idx % 6 == 0) and len(absent_classes) > 0
                    task = "det"
                    has_pixel_gt = False
                else:
                    is_neg = False
                    task = "seg"
                    has_pixel_gt = True
            elif self.mode == "matting_ft":
                is_neg = False
                task = "mat"
                has_pixel_gt = True
            elif self.mode == "eval_all":
                mod = idx % 3
                if mod == 0:
                    is_neg = False
                    task = "seg"
                    has_pixel_gt = True
                elif mod == 1:
                    is_neg = False
                    task = "mat"
                    has_pixel_gt = True
                else:
                    is_neg = len(absent_classes) > 0
                    task = "seg"
                    has_pixel_gt = not is_neg
            else:
                raise ValueError(f"Unknown dataset mode: {self.mode}")

            if is_neg:
                query_cls = str(rng.choice(absent_classes))
                matched = []
            else:
                target_obj = objects[int(rng.integers(0, len(objects)))]
                query_cls = target_obj.cls_name
                matched = [o for o in objects if o.cls_name == query_cls]

            boxes_xyxy = (
                np.stack([o.box_xyxy for o in matched], axis=0)
                if matched
                else np.zeros((0, 4), dtype=np.float32)
            )  # [Q, 4]

            include_obj_token = task in ("seg", "mat") and len(matched) > 0
            input_ids, labels, obj_positions = self.tokenizer.encode_sample(
                task=task,
                query_class=query_cls,
                num_visual_tokens=self.num_visual_tokens,
                boxes_xyxy=boxes_xyxy,
                include_obj_token=include_obj_token,
            )

            # 像素 GT：seg 用二值掩码，mat 用连续 Alpha Matte
            if has_pixel_gt and len(matched) > 0:
                if task == "mat":
                    masks = np.stack([o.alpha_matte for o in matched], axis=0)  # [Q, S, S]
                else:
                    masks = np.stack([o.binary_mask for o in matched], axis=0)  # [Q, S, S]
            else:
                masks = None

            samples.append(
                {
                    "image": torch.from_numpy(image),  # [3, S, S] float32 in [0, 1]
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),  # [L]
                    "labels": torch.tensor(labels, dtype=torch.long),  # [L]
                    "task": task,
                    "query_class": query_cls,
                    "is_negative": is_neg,
                    "obj_positions": (
                        torch.tensor(obj_positions, dtype=torch.long)
                        if (has_pixel_gt and len(obj_positions) > 0)
                        else None
                    ),
                    "obj_boxes": (
                        torch.from_numpy(boxes_xyxy)
                        if (has_pixel_gt and len(matched) > 0)
                        else None
                    ),
                    "obj_masks": (
                        torch.from_numpy(masks) if masks is not None else None
                    ),
                    # 仅评估可视化时使用（所有样本保留 GT 框便于对比）
                    "gt_boxes_all": torch.from_numpy(boxes_xyxy),  # [Q_gt, 4]
                }
            )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.samples[index]


def wevisone_collate_fn(
    batch: List[Dict[str, Any]], pad_id: int = 0
) -> Dict[str, Any]:
    """自定义 Collate 函数（对齐官方 training/sft/data.py）。

    关键设计：
    - 图像打包为规则张量 `[B, 3, S, S]`；
    - 文本序列按 Batch 内最大长度 `L_max` 右侧填充：`input_ids` 填 `pad_id`，
      `attention_mask` 有效位为 1、填充位为 0，`labels` 填充位必须填 `-100`；
    - 像素级目标（`obj_positions`, `obj_boxes`, `obj_masks`）每张图数量 `Q_b` 不同
      （纯 NTP 或负样本为 `None`），因此保留为长度 `B` 的 `List[Optional[Tensor]]`，
      避免无意义的零填充，与官方 `WeVisOneForTraining.forward` 接口完全一致！
    """
    b = len(batch)
    images = torch.stack([item["image"] for item in batch], dim=0)  # [B, 3, S, S]
    max_len = max(int(item["input_ids"].shape[0]) for item in batch)

    input_ids = torch.full((b, max_len), pad_id, dtype=torch.long)  # [B, L_max]
    attention_mask = torch.zeros((b, max_len), dtype=torch.long)  # [B, L_max]
    labels = torch.full((b, max_len), -100, dtype=torch.long)  # [B, L_max]

    for i, item in enumerate(batch):
        seq_len = int(item["input_ids"].shape[0])
        input_ids[i, :seq_len] = item["input_ids"]
        attention_mask[i, :seq_len] = 1
        labels[i, :seq_len] = item["labels"]

    return {
        "images": images,  # [B, 3, S, S]
        "input_ids": input_ids,  # [B, L_max]
        "attention_mask": attention_mask,  # [B, L_max]
        "labels": labels,  # [B, L_max]
        "tasks": [item["task"] for item in batch],
        "query_classes": [item["query_class"] for item in batch],
        "is_negatives": [item["is_negative"] for item in batch],
        "obj_positions": [item["obj_positions"] for item in batch],
        "obj_boxes": [item["obj_boxes"] for item in batch],
        "obj_masks": [item["obj_masks"] for item in batch],
        "gt_boxes_all": [item["gt_boxes_all"] for item in batch],
    }


if __name__ == "__main__":
    tok = UnifiedPerceptionTokenizer()
    ds = WeVisOneToyDataset(num_samples=8, mode="sft_s3_joint", tokenizer=tok)
    batch = wevisone_collate_fn([ds[0], ds[1], ds[2], ds[3]], pad_id=tok.pad_id)
    print(f"Vocab size: {tok.vocab_size}, num_visual_tokens: {ds.num_visual_tokens}")
    print(f"images: {tuple(batch['images'].shape)}, input_ids: {tuple(batch['input_ids'].shape)}")
    for i in range(4):
        print(
            f"  sample[{i}] task={batch['tasks'][i]:3s} neg={str(batch['is_negatives'][i]):5s} "
            f"has_mask={batch['obj_masks'][i] is not None} | "
            f"text={tok.decode_ids(batch['input_ids'][i].tolist())}"
        )
