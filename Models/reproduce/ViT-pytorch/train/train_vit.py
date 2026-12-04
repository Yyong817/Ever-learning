import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR100

# 下面三行代码的作用是：把项目根目录临时加入 Python 的模块搜索路径里，
# 让你在 train/ 目录运行脚本时，也能导入同级目录里的 model。
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
# 从你自己编写的 Vit.py 中导入 ViT
from model.Vit import ViT

DATA_ROOT = Path(__file__).resolve().parent/ "data"

# 1. 设置超参数
BATCH_SIZE = 32
LEARNING_RATE = 3e-4
EPOCHS = 10


# 2. 选择训练设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备：", device)




# 3. 准备数据
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5)
    )
])

train_dataset = CIFAR100(
    root=str(DATA_ROOT),
    train=True,
    download=False,
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

print(len(train_loader))

# 4. 创建你自己实现的 ViT 模型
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

model = model.to(device)


# 5. 定义损失函数和优化器
loss_function = nn.CrossEntropyLoss()
optimizer = Adam(model.parameters(), lr=LEARNING_RATE)


# 6. 开始训练
for epoch in range(EPOCHS):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        # 将图片和标签移动到GPU或CPU
        images = images.to(device)
        labels = labels.to(device)

        # 第一步：清空上一次计算的梯度
        optimizer.zero_grad()

        # 第二步：前向传播
        logits = model(images)

        # 第三步：计算分类损失
        loss = loss_function(logits, labels)

        # 第四步：反向传播，计算每个参数的梯度
        loss.backward()

        # 第五步：根据梯度更新模型参数
        optimizer.step()

        # 统计这一轮的损失和正确率
        total_loss += loss.item()
        print(logits.shape)
        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
        print(labels.size())
       

    average_loss = total_loss / len(train_loader)
    accuracy = 100 * correct / total

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Loss: {average_loss:.4f} "
        f"Accuracy: {accuracy:.2f}%"
    )


# 7. 保存训练好的模型参数
torch.save(model.state_dict(), "vit_cifar100.pth")
print("训练完成，模型已保存为 vit_cifar100.pth")