"""
PF-RPN 极简复现 - 数据集构造与加载 (dataset.py)
================================================
学习重点：
1. 理解 PF-RPN 的 "Prompt-Free 单类合并协议" (对应官方 tools/merge_classes_and_sample_subset.py)：
   无论图片里是圆、矩形、三角形还是跨域新形状，全部统一归为单一类别 "object" (label = 0)。
2. 掌握目标检测任务的 PyTorch Dataset + 自定义 collate_fn 写法：
   每张图的 GT 框数量不同 (1~4 个)，不能直接 torch.stack，必须用列表打包 targets！
3. 掌握 NumPy 图像合成与数据增强（随机水平翻转时同步翻转 bbox 的 cx 坐标）。
4. 理解边界框坐标格式转换：像素坐标 (x1, y1, x2, y2) <-> 归一化中心坐标 (cx, cy, w, h) ∈ [0, 1]。
"""

from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def xyxy_to_cxcywh_norm(boxes_xyxy: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """将像素坐标 [N, 4] (x1, y1, x2, y2) 转换为归一化 [N, 4] (cx, cy, w, h) ∈ [0, 1]。"""
    if len(boxes_xyxy) == 0:
        return np.zeros((0, 4), dtype=np.float32)

    x1 = boxes_xyxy[:, 0]
    y1 = boxes_xyxy[:, 1]
    x2 = boxes_xyxy[:, 2]
    y2 = boxes_xyxy[:, 3]

    cx = (x1 + x2) * 0.5 / img_w
    cy = (y1 + y2) * 0.5 / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h

    # [N, 4]: 沿最后一维堆叠成 (cx, cy, w, h)
    return np.stack([cx, cy, w, h], axis=-1).astype(np.float32)


def cxcywh_norm_to_xyxy_pixel(boxes_cxcywh: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """将归一化 [N, 4] (cx, cy, w, h) 还原为像素坐标 [N, 4] (x1, y1, x2, y2)。"""
    if len(boxes_cxcywh) == 0:
        return np.zeros((0, 4), dtype=np.float32)

    cx = boxes_cxcywh[:, 0] * img_w
    cy = boxes_cxcywh[:, 1] * img_h
    w = boxes_cxcywh[:, 2] * img_w
    h = boxes_cxcywh[:, 3] * img_h

    x1 = np.clip(cx - 0.5 * w, 0, img_w)
    y1 = np.clip(cy - 0.5 * h, 0, img_h)
    x2 = np.clip(cx + 0.5 * w, 0, img_w)
    y2 = np.clip(cy + 0.5 * h, 0, img_h)
    return np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32)


class SyntheticUniversalObjectDataset(Dataset):
    """可控的合成通用目标数据集（用于秒级验证 PF-RPN 的多目标定位与跨域泛化）。

    - domain='source'（源域训练集）：包含矩形、圆形，偏暖色前景 + 浅灰纹理背景。
    - domain='target'（未见跨域测试集）：包含菱形、十字形，偏冷色前景 + 深蓝偏暗背景（模拟水下/遥感域偏移）。
    - 遵循 PF-RPN 协议：所有形状的原始类别（rect/circle/diamond/cross）全部合并为统一类 `object` (label=0)。
    """

    def __init__(
        self,
        num_samples: int = 200,
        img_size: int = 128,
        min_objs: int = 1,
        max_objs: int = 4,
        domain: str = "source",
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.img_size = img_size
        self.min_objs = min_objs
        self.max_objs = max_objs
        self.domain = domain
        self.augment = augment
        self.seed = seed

        # 预先按确定性种子生成数据，保证每个 epoch 数据一致、方便调试和复现
        self.samples = self._generate_all_samples()

    def _generate_all_samples(self) -> List[Dict[str, Any]]:
        rng = np.random.RandomState(self.seed)
        samples: List[Dict[str, Any]] = []
        S = self.img_size

        # 预先构建像素坐标网格，利用 NumPy 广播向量化画形状（避免双重 Python for 循环！）
        # yy, xx 形状均为 [S, S]
        yy, xx = np.mgrid[0:S, 0:S]

        for idx in range(self.num_samples):
            # 1. 构造带有轻微渐变与噪声的背景 [S, S, 3], float32 ∈ [0, 1]
            if self.domain == "source":
                base_bg = rng.uniform(0.75, 0.92, size=(1, 1, 3)).astype(np.float32)
            else:
                # target 跨域模拟偏暗冷色调背景（类似水下 UODD / 夜间场景）
                base_bg = np.array([[[0.12, 0.22, 0.30]]], dtype=np.float32) + rng.uniform(
                    -0.05, 0.05, size=(1, 1, 3)
                ).astype(np.float32)

            grad = np.linspace(-0.06, 0.06, S, dtype=np.float32)[:, None, None]  # [S, 1, 1]
            noise = rng.normal(0.0, 0.025, size=(S, S, 3)).astype(np.float32)
            img = np.clip(base_bg + grad + noise, 0.0, 1.0)  # [S, S, 3]

            num_objs = int(rng.randint(self.min_objs, self.max_objs + 1))
            boxes_xyxy: List[List[float]] = []
            raw_categories: List[str] = []

            for _ in range(num_objs):
                # 尝试放置一个不与已有框过度重叠的目标
                placed = False
                for _attempt in range(15):
                    bw = int(rng.randint(max(16, S // 8), max(28, S // 3)))
                    bh = int(rng.randint(max(16, S // 8), max(28, S // 3)))
                    x1 = int(rng.randint(4, S - bw - 4))
                    y1 = int(rng.randint(4, S - bh - 4))
                    x2 = x1 + bw
                    y2 = y1 + bh

                    # 检查与已放置目标的 IoU，避免完全遮挡导致 GT 不可见
                    if self._max_iou_with_existing([x1, y1, x2, y2], boxes_xyxy) < 0.25:
                        placed = True
                        break
                if not placed:
                    continue

                cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                rx, ry = max(bw * 0.5, 1.0), max(bh * 0.5, 1.0)

                # 根据 domain 选择不同形状和前景配色
                if self.domain == "source":
                    shape = rng.choice(["rect", "ellipse"])
                    color = rng.uniform(0.05, 0.65, size=(3,)).astype(np.float32)
                    # 保证与浅色背景有清晰对比度
                    color[rng.randint(0, 3)] = rng.uniform(0.05, 0.25)
                else:
                    shape = rng.choice(["diamond", "cross"])
                    color = rng.uniform(0.55, 0.98, size=(3,)).astype(np.float32)

                # 利用 NumPy 向量化布尔掩码绘制不同几何形状，mask 形状为 [S, S]
                if shape == "rect":
                    mask = (xx >= x1) & (xx < x2) & (yy >= y1) & (yy < y2)
                elif shape == "ellipse":
                    mask = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
                elif shape == "diamond":
                    mask = (np.abs(xx - cx) / rx + np.abs(yy - cy) / ry) <= 1.0
                else:  # cross（十字形）
                    horiz = (np.abs(yy - cy) <= ry * 0.35) & (xx >= x1) & (xx < x2)
                    vert = (np.abs(xx - cx) <= rx * 0.35) & (yy >= y1) & (yy < y2)
                    mask = horiz | vert

                # 填充前景颜色 + 轻微内部纹理，让视觉特征更丰富
                img[mask] = color
                boxes_xyxy.append([float(x1), float(y1), float(x2), float(y2)])
                raw_categories.append(shape)

            # 兜底：保证每张图至少有 1 个目标，方便单图可视化与教学演示
            if len(boxes_xyxy) == 0:
                x1, y1, x2, y2 = S // 4, S // 4, S // 2, S // 2
                img[y1:y2, x1:x2] = np.array([0.8, 0.2, 0.2], dtype=np.float32)
                boxes_xyxy.append([float(x1), float(y1), float(x2), float(y2)])
                raw_categories.append("rect")

            boxes_np = np.array(boxes_xyxy, dtype=np.float32)  # [N_gt, 4]
            samples.append(
                {
                    "image_id": idx,
                    "image": img,                      # [H, W, 3], float32 ∈ [0, 1]
                    "boxes_xyxy": boxes_np,            # [N_gt, 4] 像素坐标
                    "raw_categories": raw_categories,  # 原始多类别名（仅记录用）
                }
            )
        return samples

    @staticmethod
    def _max_iou_with_existing(box: List[int], existing: List[List[float]]) -> float:
        """纯 NumPy 计算候选框与已有框集合的最大 IoU。"""
        if not existing:
            return 0.0
        b = np.array(box, dtype=np.float32)        # [4]
        ex = np.array(existing, dtype=np.float32)  # [M, 4]

        inter_x1 = np.maximum(b[0], ex[:, 0])
        inter_y1 = np.maximum(b[1], ex[:, 1])
        inter_x2 = np.minimum(b[2], ex[:, 2])
        inter_y2 = np.minimum(b[3], ex[:, 3])

        inter_w = np.maximum(0.0, inter_x2 - inter_x1)
        inter_h = np.maximum(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h

        area_b = (b[2] - b[0]) * (b[3] - b[1])
        area_ex = (ex[:, 2] - ex[:, 0]) * (ex[:, 3] - ex[:, 1])
        union = area_b + area_ex - inter_area + 1e-6
        return float(np.max(inter_area / union))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        sample = self.samples[index]
        img = sample["image"].copy()             # [H, W, 3]
        boxes_xyxy = sample["boxes_xyxy"].copy() # [N_gt, 4]
        H, W, _ = img.shape

        # ===== 1. 随机水平翻转数据增强（对应官方 train_pipeline 的 RandomFlip） =====
        if self.augment and np.random.rand() < 0.5:
            img = img[:, ::-1, :].copy()  # 水平翻转必须 .copy()，避免负步长导致 torch.from_numpy 报错！
            old_x1 = boxes_xyxy[:, 0].copy()
            old_x2 = boxes_xyxy[:, 2].copy()
            boxes_xyxy[:, 0] = W - old_x2
            boxes_xyxy[:, 2] = W - old_x1

        # ===== 2. 图像转 CHW Tensor 并标准化 =====
        # [H, W, 3] -> [3, H, W]
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).contiguous()
        # 类似 ImageNet 标准化，使输入均值为 0 附近，利于网络稳定收敛
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_norm = (img_tensor - mean) / std  # [3, H, W]

        # ===== 3. PF-RPN 核心数据协议：所有类别统一合并为单一类别 "object" (id=0) =====
        # 对应官方 tools/merge_classes_and_sample_subset.py 中的 merge_coco_categories()
        num_gt = len(boxes_xyxy)
        boxes_cxcywh = xyxy_to_cxcywh_norm(boxes_xyxy, img_w=W, img_h=H)  # [N_gt, 4]

        # 官方 pf_rpn.py L500-510 & grounding_dino_head.py L570-574：
        # 伪文本长度为 3（模拟 [CLS] object [SEP]），只有索引 1 是正类 token！
        positive_maps = torch.zeros((num_gt, 3), dtype=torch.float32)  # [N_gt, 3]
        positive_maps[:, 1] = 1.0  # [0, 1, 0]

        target = {
            "image_id": sample["image_id"],
            "boxes": torch.from_numpy(boxes_cxcywh),           # [N_gt, 4], 归一化 (cx, cy, w, h)
            "boxes_xyxy": torch.from_numpy(boxes_xyxy),        # [N_gt, 4], 像素坐标 (x1, y1, x2, y2)
            "labels": torch.zeros((num_gt,), dtype=torch.long),# [N_gt], 全 0 表示 "object"
            "positive_maps": positive_maps,                    # [N_gt, 3], 每行都是 [0, 1, 0]
            "img_size": (H, W),
            "raw_image": img_tensor,                           # [3, H, W] ∈ [0, 1]，仅用于可视化
        }
        return img_norm, target


def detection_collate_fn(
    batch: List[Tuple[torch.Tensor, Dict[str, Any]]]
) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    """目标检测必备自定义 collate_fn：
    - 图像尺寸一致，可以直接 stack 成 [B, 3, H, W]；
    - 每张图的 GT 数量 N_gt 不同，所以 targets 保持为长度为 B 的 list[dict]。
    """
    images = torch.stack([item[0] for item in batch], dim=0)  # [B, 3, H, W]
    targets = [item[1] for item in batch]                     # List[Dict], 长度 B
    return images, targets


def build_dataloaders(
    train_size: int = 160,
    val_size: int = 32,
    img_size: int = 128,
    batch_size: int = 8,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """构建源域训练集、源域验证集，以及跨域零样本测试集（模拟 CD-FSOD 评估）。"""
    train_ds = SyntheticUniversalObjectDataset(
        num_samples=train_size, img_size=img_size, domain="source", augment=True, seed=seed
    )
    val_ds = SyntheticUniversalObjectDataset(
        num_samples=val_size, img_size=img_size, domain="source", augment=False, seed=seed + 100
    )
    cross_domain_ds = SyntheticUniversalObjectDataset(
        num_samples=val_size, img_size=img_size, domain="target", augment=False, seed=seed + 200
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=detection_collate_fn,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=detection_collate_fn,
    )
    cross_loader = DataLoader(
        cross_domain_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=detection_collate_fn,
    )
    return train_loader, val_loader, cross_loader


if __name__ == "__main__":
    train_loader, _, cross_loader = build_dataloaders(train_size=16, val_size=8, batch_size=4)
    imgs, tgts = next(iter(train_loader))
    print(f"[Dataset Check] images shape: {tuple(imgs.shape)}")
    print(f"[Dataset Check] batch size of targets: {len(tgts)}")
    print(f"[Dataset Check] sample 0 boxes (cxcywh norm): {tgts[0]['boxes'].shape}, positive_maps: {tgts[0]['positive_maps'][0].tolist()}")
