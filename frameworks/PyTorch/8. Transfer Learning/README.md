# Module 8: Transfer Learning

**Path:** Computer Vision

**Nodes taught here:** `torchvision.models`, freezing/unfreezing layers, fine-tuning, feature extraction  
**Prerequisite modules:** [7. Computer Vision](../7.%20Computer%20Vision/README.md)

---

## 8.1 What Is Transfer Learning?

Training a CNN from scratch requires large datasets and many GPU-hours. Transfer learning instead starts with a model pre-trained on a large dataset (usually ImageNet, with 1.2M images and 1000 classes) and adapts it to a new task. This works because early CNN layers learn universal features (edges, textures) that transfer across domains.

Two strategies:
- **Feature extraction** — freeze all pre-trained weights; only train a new classification head
- **Fine-tuning** — unfreeze some or all layers after initial training, using a small learning rate

---

## 8.2 Loading a Pre-trained Model

```python
import torchvision.models as models

# Load ResNet-50 pre-trained on ImageNet
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
print(model)   # prints the full architecture
```

Available models include: `resnet18/34/50/101/152`, `efficientnet_b0–b7`, `vgg16`, `mobilenet_v3_large`, `vit_b_16` (Vision Transformer), and more.

---

## 8.3 Strategy 1 — Feature Extraction (Freeze Everything)

```python
import torch, torch.nn as nn
import torchvision.models as models

device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Load pretrained backbone
backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

# 2. Freeze all parameters
for param in backbone.parameters():
    param.requires_grad = False

# 3. Replace the final classification layer
num_classes = 5
backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
# Only backbone.fc has requires_grad=True now

model = backbone.to(device)

# 4. Only pass trainable params to optimizer
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-3
)
```

---

## 8.4 Strategy 2 — Fine-Tuning (Unfreeze Backbone)

```python
# Phase 1: train head only for a few epochs
for param in backbone.parameters():
    param.requires_grad = False
backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
optimizer = torch.optim.Adam(backbone.fc.parameters(), lr=1e-3)
# ... train for 5 epochs ...

# Phase 2: unfreeze backbone and fine-tune with a small lr
for param in backbone.parameters():
    param.requires_grad = True
optimizer = torch.optim.AdamW(backbone.parameters(), lr=1e-5)   # 100x smaller lr
# ... train for 10 more epochs ...
```

The low learning rate prevents destroying the learned representations while still allowing the model to adapt to the new domain.

---

## 8.5 Complete Transfer Learning Example

```python
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

# --- Transforms (ImageNet normalization required for pretrained models) ---
train_tfm = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
val_tfm = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# --- Data (ImageFolder expects root/class/image.jpg layout) ---
train_ds = datasets.ImageFolder("./data/train", transform=train_tfm)
val_ds   = datasets.ImageFolder("./data/val",   transform=val_tfm)
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=4)
val_loader   = DataLoader(val_ds,   batch_size=64, shuffle=False, num_workers=4)

# --- Model ---
device = "cuda" if torch.cuda.is_available() else "cpu"
model  = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
for param in model.parameters():
    param.requires_grad = False
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(train_ds.classes))
model = model.to(device)

# --- Train head only ---
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)
loss_fn   = nn.CrossEntropyLoss()

for epoch in range(10):
    model.train()
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        loss = loss_fn(model(imgs), labels)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    # ... validate ...
```

---

## 8.6 Inspecting and Modifying Architectures

```python
model = models.resnet50(weights=None)   # architecture only, no pretrained weights

# View final layer name and shape
print(model.fc)   # Linear(in_features=2048, out_features=1000, bias=True)

# Replace for 3-class task
model.fc = nn.Sequential(
    nn.Linear(2048, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 3),
)
```

---

## 8.7 Choosing Which Layers to Freeze

| Available data | Similarity to ImageNet | Recommended strategy |
|---------------|----------------------|---------------------|
| Small (~1K)   | High                 | Feature extraction (freeze all backbone) |
| Small (~1K)   | Low                  | Fine-tune last 1–2 blocks |
| Medium (10K)  | High                 | Fine-tune last block |
| Large (100K+) | Any                  | Fine-tune full model or train from scratch |

---

## Knowledge Check

**Questions**
1. What is the difference between feature extraction and fine-tuning?
2. Why must you normalize images with ImageNet's mean/std when using a pretrained `torchvision.models`?
3. How do you ensure that only the new classification head parameters are passed to the optimizer?
4. Why is the learning rate much smaller during fine-tuning than during training from scratch?
5. If you have 500 images of medical X-rays (very different from ImageNet), should you freeze the backbone?

**Problems**
1. Download the `torchvision.datasets.Flowers102` dataset. Fine-tune a pretrained `resnet18` to classify the 102 flower species. Report top-1 test accuracy.
2. Compare feature extraction vs fine-tuning on the same dataset. Plot validation accuracy vs epoch for both strategies.
3. Replace ResNet-18's fully connected layer with a 3-layer MLP (2048 → 512 → 128 → num_classes). Does this help compared to a single linear layer?
4. Build a feature extractor that outputs the 512-d penultimate embedding from ResNet-18 (remove the `fc` layer). Use these embeddings to train an sklearn `SVC` classifier and report accuracy.
