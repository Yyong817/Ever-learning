import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR100
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from model.SimpleVit import SimpleViT

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device: ",device)


BATCH_SIZE = 32
LEARNING_RATE = 3e-4
EPOCHS = 10

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean = (0.5,0.5,0.5),
        std = (0.5,0.5,0.5)
    )
]
)

train_dataset = CIFAR100(
    root = str(Path(__file__).resolve().parent/"data"),
    train = True,
    download = False,
    transform = transform
)

train_dataloader = DataLoader(train_dataset,batch_size = BATCH_SIZE,shuffle = True,drop_last = True)

model = SimpleViT(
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

loss_function = nn.CrossEntropyLoss()
optimizer = Adam(model.parameters(),lr = LEARNING_RATE)

for _ in range(EPOCHS):
    model.train()
    total_loss = 0
    average_loss = 0
    correct = 0

    for images,labels in train_dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        logits = model(images)

        loss = loss_function(logits,labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()
        prediction = logits.argmax(dim=1)
        correct += (prediction == labels).sum().item()

    average_loss = total_loss / len(train_dataloader)

    correct_rate = correct / (len(train_dataloader) * BATCH_SIZE) * 100

    print("Epoch:",_," average loss: ",average_loss," correct_rate: ",correct_rate,"%")

torch.save(model.state_dict(),"simple_vit100.pth")
print("Finish train!")
        