import torch
import cv2
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR100


import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from model.Vit import ViT


# 数据集路径。根据你的目录结构，inference_vit.py和train文件夹同级
DATA_ROOT = Path(__file__).resolve().parents[1] / "train" / "data"
MODEL_PATH = Path(__file__).resolve().parents[1] / "train" / "vit_cifar100.pth"
BATCH_SIZE = 32


def tensor_to_bgr_image(image, scale=4):
    image = image.detach().cpu() * 0.5 + 0.5
    image = image.clamp(0, 1)
    image = image.permute(1, 2, 0).numpy()
    image = (image * 255).astype(np.uint8)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    height, width = image.shape[:2]
    return cv2.resize(
        image,
        (width * scale, height * scale),
        interpolation=cv2.INTER_NEAREST
    )


def put_text_lines(image, lines, color):
    x, y = 6, 18
    for line in lines:
        cv2.putText(
            image,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA
        )
        y += 18


def show_image_grid_cv2(window_name, images, text_lines, cols=4, scale=4):
    rows = (len(images) + cols - 1) // cols
    image_size = 32 * scale
    tile_h = 32 * scale + 58
    tile_w = max(image_size, 220)
    canvas = np.full((rows * tile_h, cols * tile_w, 3), 255, dtype=np.uint8)

    for idx, image in enumerate(images):
        row, col = divmod(idx, cols)
        x0 = col * tile_w
        y0 = row * tile_h
        image_x = x0 + (tile_w - image_size) // 2
        bgr_image = tensor_to_bgr_image(image, scale=scale)
        canvas[y0:y0 + bgr_image.shape[0], image_x:image_x + bgr_image.shape[1]] = bgr_image
        put_text_lines(
            canvas[y0 + bgr_image.shape[0]:y0 + tile_h, x0:x0 + tile_w],
            text_lines[idx]["lines"],
            text_lines[idx]["color"]
        )

    cv2.imshow(window_name, canvas)
    cv2.waitKey(0)
    cv2.destroyWindow(window_name)


# 1. 测试图片的处理方式必须和训练时相同
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5)
    )
])


# 2. 读取CIFAR-100测试集
test_dataset = CIFAR100(
    root=DATA_ROOT,
    train=False,
    download=False,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("测试集图片数量：", len(test_dataset))
print("类别数量：", len(test_dataset.classes))


# 3. 显示测试集中的前8张图片
preview_images = []
preview_text = []

for i in range(8):
    image, label = test_dataset[i]

    # 将[-1, 1]恢复到[0, 1]，用于显示
    preview_images.append(image)
    preview_text.append({
        "lines": [test_dataset.classes[label]],
        "color": (0, 128, 0)
    })

show_image_grid_cv2(
    "CIFAR-100 preview",
    preview_images,
    preview_text,
    cols=4,
    scale=4
)


# 4. 创建模型，参数必须和训练时相同
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = ViT(
    image_size=32,
    patch_size=4,
    num_classes=100,
    dim=128,
    depth=6,
    heads=8,
    dim_head=64,
    mlp_dim=512
)

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()


# 5. 使用整个测试集计算准确率
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        predictions = logits.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

accuracy = 100 * correct / total
print(f"测试集准确率：{accuracy:.2f}%")


# 6. 取一个batch进行预测并可视化
images, labels = next(iter(test_loader))
images = images.to(device)

with torch.no_grad():
    logits = model(images)
    probabilities = torch.softmax(logits, dim=1)
    print(probabilities)
    print(probabilities.shape)
    print(probabilities.max(dim=1))
    confidence, predictions = probabilities.max(dim=1)

images = images.cpu()
predictions = predictions.cpu()
confidence = confidence.cpu()

result_images = []
result_text = []

for i in range(16):
    real_name = test_dataset.classes[labels[i].item()]
    predicted_name = test_dataset.classes[predictions[i].item()]

    text_color = (0, 150, 0) if predictions[i].item() == labels[i].item() else (0, 0, 220)
    result_images.append(images[i])
    result_text.append({
        "lines": [
            f"Real: {real_name}",
            f"Pred: {predicted_name}",
            f"{confidence[i].item() * 100:.1f}%"
        ],
        "color": text_color
    })

show_image_grid_cv2(
    "CIFAR-100 predictions",
    result_images,
    result_text,
    cols=4,
    scale=4
)
