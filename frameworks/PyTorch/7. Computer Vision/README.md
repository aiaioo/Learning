# Module 7: Computer Vision

**Path:** Computer Vision

**Nodes taught here:** `nn.Conv2d`, `nn.MaxPool2d`, `nn.AdaptiveAvgPool2d`, CNN architecture patterns, `torchvision`, `nn.Flatten`  
**Prerequisite modules:** [5. Data Pipeline](../5.%20Data%20Pipeline/README.md), [6. Training Loop](../6.%20Training%20Loop/README.md)

---

## 7.1 Why Convolutions?

Fully-connected layers treat all input features equally — they have no notion of spatial proximity. Convolutional layers exploit the structure of images:
- **Local connectivity** — each filter only looks at a small patch
- **Weight sharing** — the same filter slides across the whole image
- **Translation invariance** — features detected anywhere produce the same response

This makes CNNs dramatically more parameter-efficient than MLPs for image data.

---

## 7.2 `nn.Conv2d`

```python
import torch, torch.nn as nn

conv = nn.Conv2d(
    in_channels=3,    # e.g. RGB image
    out_channels=32,  # number of filters (feature maps)
    kernel_size=3,    # 3x3 filter
    stride=1,         # step size
    padding=1,        # pad input so output same spatial size as input
    bias=True,
)

x = torch.randn(8, 3, 32, 32)  # (batch, channels, height, width)
out = conv(x)
print(out.shape)  # torch.Size([8, 32, 32, 32])  — 32 feature maps, same H/W
```

**Output spatial size formula:**
```
H_out = floor((H_in + 2*padding - kernel_size) / stride) + 1
```

With `padding=kernel_size//2` and `stride=1`, `H_out = H_in` (same-padding).

---

## 7.3 `nn.MaxPool2d` and `nn.AvgPool2d`

Pooling reduces spatial dimensions, building spatial hierarchy and reducing computation.

```python
pool = nn.MaxPool2d(kernel_size=2, stride=2)   # halves H and W

x = torch.randn(8, 32, 32, 32)
print(pool(x).shape)   # torch.Size([8, 32, 16, 16])
```

`nn.AdaptiveAvgPool2d(output_size)` pools to any target size regardless of input size — used at the end of modern CNN backbones.

```python
gap = nn.AdaptiveAvgPool2d((1, 1))   # Global Average Pooling
x   = torch.randn(8, 512, 7, 7)
print(gap(x).shape)                  # torch.Size([8, 512, 1, 1])
```

---

## 7.4 `nn.Flatten`

After the convolutional and pooling layers, we `Flatten` the spatial dimensions before the classification head.

```python
flatten = nn.Flatten()
x = torch.randn(8, 512, 1, 1)
print(flatten(x).shape)   # torch.Size([8, 512])
```

---

## 7.5 Building a Complete CNN

```python
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            # Block 2
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            # Block 3
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

model = SimpleCNN(num_classes=10)
x = torch.randn(4, 1, 28, 28)   # grayscale MNIST-sized images
print(model(x).shape)            # torch.Size([4, 10])
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
```

---

## 7.6 Training SimpleCNN on FashionMNIST

```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,)),  # FashionMNIST stats
])

train_ds = datasets.FashionMNIST("./data", train=True,  download=True, transform=transform)
test_ds  = datasets.FashionMNIST("./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True,  num_workers=2)
test_loader  = DataLoader(test_ds,  batch_size=256, shuffle=False, num_workers=2)

model     = SimpleCNN(num_classes=10).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)
loss_fn   = nn.CrossEntropyLoss()

for epoch in range(1, 16):
    model.train()
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        loss = loss_fn(model(imgs), labels)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    scheduler.step()

    model.eval()
    correct = 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            correct += (model(imgs).argmax(1) == labels).sum().item()
    print(f"Epoch {epoch:2d} | Test Acc: {correct/len(test_ds):.3f}")
# Expect ~92% after 15 epochs
```

---

## 7.7 Batch Normalization in CNNs

`nn.BatchNorm2d` is the standard between Conv and ReLU in residual networks.

```python
block = nn.Sequential(
    nn.Conv2d(64, 64, 3, padding=1),
    nn.BatchNorm2d(64),
    nn.ReLU(),
)
```

BatchNorm stabilizes training, allows higher learning rates, and acts as a mild regularizer.

---

## 7.8 Residual Connections (Skip Connections)

The key insight of ResNet: add the input directly to the output of a block, learning a residual mapping.

```python
class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(channels)
        self.relu  = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + x)   # skip connection

block = ResBlock(64)
x = torch.randn(4, 64, 16, 16)
print(block(x).shape)   # torch.Size([4, 64, 16, 16])
```

---

## Knowledge Check

**Questions**
1. With `in_channels=3`, `out_channels=64`, `kernel_size=5`, `padding=2`, `stride=1`, what is the output shape if the input is (batch=8, channels=3, H=224, W=224)?
2. Why does a CNN typically use fewer parameters than an MLP of comparable depth for image tasks?
3. What is the purpose of `AdaptiveAvgPool2d` vs `MaxPool2d`?
4. Why is BatchNorm placed between Conv and ReLU rather than after ReLU?
5. What problem do residual connections solve?

**Problems**
1. Build a CNN with 3 conv blocks (Conv→BN→ReLU→MaxPool) followed by a classifier head. Train it on CIFAR-10. Report test accuracy after 20 epochs.
2. Implement a ResBlock as shown above. Build a small ResNet (4 residual blocks) and train on FashionMNIST. Compare accuracy to the `SimpleCNN`.
3. Visualize the learned filters of `SimpleCNN`'s first conv layer after training by plotting them as 32 grayscale images.
4. Implement a CNN for regression: predict the rotation angle (0–360°) of a randomly rotated MNIST digit. Use MSELoss.
