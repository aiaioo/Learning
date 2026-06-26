# Module 4: Neural Networks

**Path:** Core Workflow

**Nodes taught here:** `nn.Module`, `nn.Parameter`, `nn.Sequential`, `nn.Linear`, activation functions, dropout, batch/layer norm, loss functions  
**Prerequisite modules:** [3. Autograd](../3.%20Autograd/README.md)

---

## 4.1 `torch.nn.Module` — The Base Class for Everything

Every layer, model, loss function, and container in PyTorch inherits from `nn.Module`. It handles:
- Parameter registration and tracking
- Moving all parameters to a device with `.to(device)`
- Switching between training and evaluation mode
- Saving and loading state

```python
import torch
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()            # always call this first
        self.fc = nn.Linear(10, 5)

    def forward(self, x):
        return self.fc(x)

model = MyModel()
x = torch.randn(3, 10)
out = model(x)           # calls model.forward(x) automatically
print(out.shape)         # torch.Size([3, 5])
```

**Key rule:** define layers as attributes in `__init__`; PyTorch auto-registers them as parameters.

---

## 4.2 Inspecting a Model

```python
# Print architecture
print(model)

# List all named parameters
for name, param in model.named_parameters():
    print(name, param.shape)

# Total parameter count
total = sum(p.numel() for p in model.parameters())
print(f"Parameters: {total:,}")
```

---

## 4.3 `nn.Parameter` — Making a Tensor a Learnable Parameter

When you assign a `nn.Parameter` to a module attribute, it is automatically included in `model.parameters()` and will be updated by the optimizer.

```python
class LinearManual(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_f, in_f) * 0.01)
        self.bias   = nn.Parameter(torch.zeros(out_f))

    def forward(self, x):
        return x @ self.weight.T + self.bias
```

---

## 4.4 `nn.Linear` — Fully Connected Layer

`nn.Linear(in_features, out_features)` implements y = xW^T + b.

```python
fc = nn.Linear(784, 256)
print(fc.weight.shape)   # torch.Size([256, 784])
print(fc.bias.shape)     # torch.Size([256])

x = torch.randn(32, 784)   # batch of 32 samples, 784 features each
out = fc(x)                 # (32, 256)
```

---

## 4.5 Activation Functions

Activations introduce non-linearity, allowing networks to approximate any function.

```python
relu    = nn.ReLU()        # max(0, x)
sigmoid = nn.Sigmoid()     # 1 / (1 + e^-x), output in (0, 1)
tanh    = nn.Tanh()        # (e^x - e^-x)/(e^x + e^-x), output in (-1, 1)
gelu    = nn.GELU()        # Gaussian Error Linear Unit — used in Transformers
leaky   = nn.LeakyReLU(negative_slope=0.01)

x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
print(relu(x))     # tensor([0., 0., 0., 1., 2.])
print(sigmoid(x))  # tensor([0.1192, 0.2689, 0.5000, 0.7311, 0.8808])
```

You can also use the functional API for activations (no state, slightly less code):

```python
import torch.nn.functional as F
out = F.relu(x)
out = F.gelu(x)
```

---

## 4.6 `nn.Sequential` — Quick Stacking

`nn.Sequential` chains layers in order, calling each in turn during `forward`.

```python
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
)

x = torch.randn(32, 784)
out = model(x)   # (32, 10)
```

Use `nn.Sequential` for simple pipelines. Use a custom `nn.Module` subclass when you need branching, skip connections, or multiple inputs/outputs.

---

## 4.7 Dropout

Dropout randomly zeros a fraction `p` of elements during training, helping prevent overfitting. It is automatically disabled during `model.eval()`.

```python
dropout = nn.Dropout(p=0.5)      # zero 50% of activations
x = torch.ones(4)
model.train()
print(dropout(x))   # some zeros: tensor([0., 2., 0., 2.]) (values scaled by 1/(1-p))

model.eval()
print(dropout(x))   # tensor([1., 1., 1., 1.])  — identity during eval
```

---

## 4.8 Batch Normalization and Layer Normalization

### BatchNorm

Normalizes across the batch dimension — effective in CNNs.

```python
bn = nn.BatchNorm1d(256)    # 256 features
x = torch.randn(32, 256)    # 32 samples
out = bn(x)                 # normalized per feature across batch
```

### LayerNorm

Normalizes across the feature dimension — standard in Transformers.

```python
ln = nn.LayerNorm(256)
x = torch.randn(32, 256)
out = ln(x)   # normalized per sample across features
```

---

## 4.9 Loss Functions

Loss functions measure how wrong the model's predictions are. They are also `nn.Module` subclasses.

| Loss | Use Case |
|------|---------|
| `nn.MSELoss()` | Regression |
| `nn.L1Loss()` | Regression, outlier-robust |
| `nn.BCEWithLogitsLoss()` | Binary classification (takes raw logits) |
| `nn.CrossEntropyLoss()` | Multi-class classification (takes raw logits) |
| `nn.NLLLoss()` | Multi-class with log-softmax output |

```python
# Multi-class classification example
criterion = nn.CrossEntropyLoss()
logits = torch.randn(8, 10)      # 8 samples, 10 classes (raw scores)
targets = torch.randint(0, 10, (8,))   # true class indices (int64)
loss = criterion(logits, targets)
print(loss)   # scalar tensor
```

`CrossEntropyLoss` applies `log_softmax` internally — do **not** apply softmax before passing to it.

---

## 4.10 `model.train()` and `model.eval()`

```python
model.train()   # enables Dropout and BatchNorm's batch statistics
model.eval()    # disables Dropout; BatchNorm uses running stats

# Always pair eval() with no_grad() during inference:
with torch.no_grad():
    model.eval()
    predictions = model(x_test)
```

---

## 4.11 Putting It Together — A Two-Layer Classifier

```python
import torch
import torch.nn as nn

class Classifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)

model = Classifier(input_dim=784, hidden_dim=256, num_classes=10)
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
# Parameters: 203,530
```

---

## Knowledge Check

**Questions**
1. Why must you call `super().__init__()` in a `nn.Module` subclass?
2. What is the difference between `nn.ReLU()` and `F.relu`? When would you prefer one over the other?
3. Why does `CrossEntropyLoss` expect raw logits rather than probabilities?
4. What changes between `model.train()` and `model.eval()`?
5. How does `nn.Parameter` differ from a regular tensor assigned as a module attribute?

**Problems**
1. Build a 3-layer MLP (input→512→256→10) with ReLU activations and BatchNorm after each hidden layer. Count its parameters.
2. Implement `nn.Linear` from scratch as a custom `nn.Module` using `nn.Parameter`. Verify it produces the same output as the built-in version on the same input (after copying weights).
3. Train the `Classifier` above on the `sklearn.datasets.make_classification` dataset (1000 samples, 20 features, 3 classes) for 100 epochs. Report final training accuracy.
4. Experiment with dropout: train the same model with p=0.0 and p=0.5 and compare validation accuracy on a held-out 20% split. Which generalizes better?
