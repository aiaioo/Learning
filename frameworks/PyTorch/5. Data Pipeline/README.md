# Module 5: Data Pipeline

**Path:** Data Pipeline

**Nodes taught here:** `torch.utils.data.Dataset`, `DataLoader`, `torchvision.transforms`, custom datasets, `torchvision.datasets`  
**Prerequisite modules:** [2. Tensors](../2.%20Tensors/README.md), [4. Neural Networks](../4.%20Neural%20Networks/README.md)

---

## 5.1 Why a Data Pipeline?

Loading, preprocessing, and batching data correctly is as important as the model itself. PyTorch provides two abstractions:
- **`Dataset`** — knows _how_ to load a single sample
- **`DataLoader`** — wraps a `Dataset` to deliver shuffled, batched, multi-processed mini-batches

---

## 5.2 `torch.utils.data.Dataset`

Any Python class with `__len__` and `__getitem__` is a valid `Dataset`.

```python
from torch.utils.data import Dataset
import torch

class MyDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
```

`__getitem__` is called with a single integer index and must return one (sample, label) pair.

---

## 5.3 `torch.utils.data.DataLoader`

`DataLoader` turns a `Dataset` into an iterator that yields mini-batches.

```python
from torch.utils.data import DataLoader
import torch, numpy as np

X = np.random.randn(1000, 20).astype("float32")
y = np.random.randint(0, 3, size=1000)

dataset = MyDataset(X, y)
loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,       # shuffle every epoch
    num_workers=2,      # parallel data loading processes
    pin_memory=True,    # faster GPU transfers (use with CUDA)
    drop_last=False,    # keep the last partial batch
)

for batch_X, batch_y in loader:
    print(batch_X.shape, batch_y.shape)
    break
# torch.Size([32, 20]) torch.Size([32])
```

**Key parameters:**

| Parameter | Effect |
|-----------|--------|
| `batch_size` | Samples per batch |
| `shuffle=True` | Randomize order each epoch |
| `num_workers` | Background processes for loading (0 = main process only) |
| `pin_memory=True` | Use pinned RAM for faster CPU→GPU transfer |
| `drop_last=True` | Discard the last batch if smaller than `batch_size` |

---

## 5.4 Train / Validation / Test Splits

```python
from torch.utils.data import random_split

dataset = MyDataset(X, y)   # 1000 samples

train_size = int(0.8 * len(dataset))   # 800
val_size   = len(dataset) - train_size  # 200

train_ds, val_ds = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=64, shuffle=False)
```

---

## 5.5 `torchvision.transforms` — Image Preprocessing

`torchvision.transforms` provides composable image transforms. You can attach a transform to a `Dataset` so preprocessing runs automatically on each sample.

```python
from torchvision import transforms

transform = transforms.Compose([
    transforms.Resize((128, 128)),           # resize to 128x128
    transforms.RandomHorizontalFlip(),       # data augmentation (train only)
    transforms.ColorJitter(brightness=0.2),  # augmentation
    transforms.ToTensor(),                   # PIL Image → torch.Tensor [0, 1]
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],          # ImageNet channel means
        std=[0.229, 0.224, 0.225]            # ImageNet channel stds
    ),
])
```

Use a lighter transform for validation (no augmentation):

```python
val_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])
```

---

## 5.6 Built-in `torchvision.datasets`

Torchvision ships datasets ready to download and use.

```python
from torchvision import datasets, transforms

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))   # MNIST mean/std
])

train_ds = datasets.MNIST(
    root="./data",      # where to download
    train=True,
    download=True,
    transform=transform
)
test_ds = datasets.MNIST(root="./data", train=False, transform=transform)

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=64, shuffle=False)

images, labels = next(iter(train_loader))
print(images.shape)   # torch.Size([64, 1, 28, 28])
```

**Other built-in datasets:** `CIFAR10`, `CIFAR100`, `FashionMNIST`, `ImageNet`, `VOCDetection`.

---

## 5.7 Custom Image Dataset with `ImageFolder`

```python
from torchvision import datasets

# Expects: root/class_name/image.jpg  (one folder per class)
dataset = datasets.ImageFolder(
    root="./data/train",
    transform=transform
)
print(dataset.classes)    # ['cat', 'dog', 'fish', ...]
print(dataset.class_to_idx)  # {'cat': 0, 'dog': 1, ...}
```

---

## 5.8 Writing a Custom Image Dataset from Scratch

```python
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import pandas as pd, os

class ImageCSVDataset(Dataset):
    def __init__(self, csv_path, img_dir, transform=None):
        self.df        = pd.read_csv(csv_path)   # columns: filename, label
        self.img_dir   = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row  = self.df.iloc[idx]
        img  = Image.open(os.path.join(self.img_dir, row["filename"])).convert("RGB")
        label = int(row["label"])
        if self.transform:
            img = self.transform(img)
        return img, label
```

---

## Knowledge Check

**Questions**
1. What two methods must any `Dataset` subclass implement?
2. What does `pin_memory=True` do and when does it help?
3. Why do we use different transforms for training vs validation?
4. What directory structure does `ImageFolder` expect?
5. When would you set `num_workers=0` vs `num_workers=4`?

**Problems**
1. Download `FashionMNIST` using `torchvision.datasets`. Create train and validation `DataLoader`s (80/20 split). Print the shape of one batch from each.
2. Implement a `PolynomialDataset` that generates (x, y) pairs where y = 3x² - 2x + 1 for x drawn uniformly from [-5, 5]. Wrap it in a `DataLoader` with batch_size=16.
3. Add random noise augmentation to the `MyDataset` class: with probability 0.5 during `__getitem__`, add Gaussian noise σ=0.05 to the sample.
4. Write a custom dataset for CSV tabular data. Each row is one sample, the last column is the label. Show that iterating the corresponding `DataLoader` yields correct shapes.
