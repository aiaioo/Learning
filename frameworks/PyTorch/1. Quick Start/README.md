# Module 1: Quick Start

**Path:** Setup → First Tensor → First Model → First Training Run

**Nodes taught here:** Installation, environment setup, `torch` import, first `torch.Tensor`, first `torch.nn.Module`, first training run  
**Prerequisite modules:** None

---

## 1.1 Installation

PyTorch requires Python 3.10+. Install with pip, choosing the right build for your hardware.

```python
# CPU only
pip install torch torchvision torchaudio

# CUDA 11.8 (NVIDIA GPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Apple Silicon (MPS backend)
pip install torch torchvision torchaudio
```

Verify the installation:

```python
import torch
print(torch.__version__)          # e.g. 2.7.0
print(torch.cuda.is_available())  # True if NVIDIA GPU detected
print(torch.backends.mps.is_available())  # True on Apple Silicon
```

---

## 1.2 Picking Your Device

PyTorch runs on CPU, NVIDIA CUDA GPUs, and Apple Silicon (MPS). Pick the device once at the top of your script and move everything to it.

```python
import torch

device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
print(f"Using device: {device}")
```

---

## 1.3 Your First Tensor

A `torch.Tensor` is PyTorch's fundamental data structure — a multi-dimensional array that lives on CPU or GPU and can track gradients.

```python
import torch

# Create a 2x3 tensor of zeros
x = torch.zeros(2, 3)
print(x)
# tensor([[0., 0., 0.],
#         [0., 0., 0.]])

# Create a tensor from a Python list
y = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print(y.shape)   # torch.Size([2, 2])
print(y.dtype)   # torch.float32
```

See [Module 2: Tensors](../2.%20Tensors/README.md) for a deep dive.

---

## 1.4 Your First Neural Network

Every model in PyTorch is a `torch.nn.Module`. You subclass it, define layers in `__init__`, and write the forward pass in `forward`.

```python
import torch
import torch.nn as nn

class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(4, 8)   # 4 inputs → 8 hidden
        self.act    = nn.ReLU()
        self.layer2 = nn.Linear(8, 1)   # 8 hidden → 1 output

    def forward(self, x):
        return self.layer2(self.act(self.layer1(x)))

model = TinyNet()
print(model)
# TinyNet(
#   (layer1): Linear(in_features=4, out_features=8, bias=True)
#   (act): ReLU()
#   (layer2): Linear(in_features=8, out_features=1, bias=True)
# )
```

See [Module 4: Neural Networks](../4.%20Neural%20Networks/README.md) for a full explanation.

---

## 1.5 Your First Complete Training Run

Here is a complete end-to-end training script that fits a line y = 2x + 1:

```python
import torch
import torch.nn as nn

# --- Data ---
torch.manual_seed(42)
X = torch.randn(100, 1)
y = 2 * X + 1 + 0.1 * torch.randn(100, 1)   # y = 2x + 1 + noise

# --- Model ---
model = nn.Linear(1, 1)   # one-layer linear model

# --- Loss & Optimizer ---
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# --- Training Loop ---
for epoch in range(200):
    model.train()
    pred = model(X)                    # forward pass
    loss = loss_fn(pred, y)            # compute loss
    optimizer.zero_grad()              # clear old gradients
    loss.backward()                    # backprop
    optimizer.step()                   # update weights

    if (epoch + 1) % 50 == 0:
        print(f"Epoch {epoch+1} | Loss: {loss.item():.4f}")

# Inspect learned weights  (should be ~2 and ~1)
w, b = model.weight.item(), model.bias.item()
print(f"Learned: y = {w:.3f}x + {b:.3f}")
```

Expected output:
```
Epoch 50  | Loss: 0.0123
Epoch 100 | Loss: 0.0101
Epoch 150 | Loss: 0.0100
Epoch 200 | Loss: 0.0100
Learned: y = 1.998x + 1.003
```

This tiny script contains every essential ingredient of deep learning with PyTorch:
1. **Data** as tensors
2. **Model** as a `nn.Module`
3. **Loss function** from `nn`
4. **Optimizer** from `torch.optim`
5. **Training loop**: forward → loss → zero_grad → backward → step

Each of those five ingredients has its own module in this course.

---

## Knowledge Check

**Questions**
1. What does `torch.cuda.is_available()` return on a machine without an NVIDIA GPU?
2. What is the role of `optimizer.zero_grad()` — what goes wrong if you skip it?
3. Why must `loss.backward()` be called before `optimizer.step()`?
4. What does `model.train()` do that differs from `model.eval()`?

**Problems**
1. Install PyTorch and run the verification snippet. Print your PyTorch version and whether CUDA or MPS is available.
2. Modify the training script to fit y = -3x + 5. How many epochs does it need to converge within 0.01 MSE loss?
3. Add a second hidden layer of size 16 to `TinyNet` and retrain on the linear data. What happens to the loss?
4. Change the optimizer from `SGD` to `Adam` with `lr=0.01`. Does convergence speed change?
