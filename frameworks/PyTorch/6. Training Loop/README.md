# Module 6: Training Loop

**Path:** Core Workflow (convergence point of all prior paths)

**Nodes taught here:** Complete training loop, optimizers (`SGD`, `Adam`, `AdamW`), learning rate schedulers, `model.state_dict()`, `torch.save`/`torch.load`, validation loop  
**Prerequisite modules:** [4. Neural Networks](../4.%20Neural%20Networks/README.md), [5. Data Pipeline](../5.%20Data%20Pipeline/README.md)

---

## 6.1 The Five-Step Training Loop

Every PyTorch training loop follows the same five steps per batch:

```
1. Forward pass   — model(X) → predictions
2. Compute loss   — loss_fn(predictions, targets)
3. Zero gradients — optimizer.zero_grad()
4. Backward pass  — loss.backward()
5. Update weights — optimizer.step()
```

```python
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ---- Setup ----
torch.manual_seed(42)
X = torch.randn(500, 10)
y = (X[:, 0] + X[:, 1] > 0).long()   # binary classification

dataset = TensorDataset(X, y)
loader  = DataLoader(dataset, batch_size=32, shuffle=True)

model     = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2))
loss_fn   = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# ---- Training loop ----
for epoch in range(20):
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        pred = model(X_batch)            # 1. forward
        loss = loss_fn(pred, y_batch)    # 2. loss
        optimizer.zero_grad()            # 3. zero grads
        loss.backward()                  # 4. backward
        optimizer.step()                 # 5. update
        total_loss += loss.item()
    print(f"Epoch {epoch+1:2d} | loss: {total_loss/len(loader):.4f}")
```

---

## 6.2 Optimizers

### SGD (Stochastic Gradient Descent)

```python
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,       # accelerates convergence (typical: 0.9)
    weight_decay=1e-4,  # L2 regularization
    nesterov=True,
)
```

### Adam

Adam adapts the learning rate per parameter using first and second moment estimates. It usually converges faster than SGD and requires less learning-rate tuning.

```python
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3,        # typical default
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0,
)
```

### AdamW (Adam + decoupled weight decay)

AdamW is preferred over Adam when using weight decay — it decouples L2 regularization from the adaptive learning rate, which prevents weight decay from being dampened in high-gradient directions.

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3,
    weight_decay=0.01,
)
```

**Rule of thumb:** Start with AdamW for most tasks; switch to SGD with momentum for computer vision where SGD often generalizes better.

---

## 6.3 Learning Rate Schedulers

A fixed learning rate is rarely optimal. Schedulers decay it over time.

```python
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

# StepLR — multiply by gamma every step_size epochs
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

# CosineAnnealingLR — smooth cosine decay to eta_min
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-5)

# OneCycleLR — warmup then decay (great default for many tasks)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=1e-2, steps_per_epoch=len(loader), epochs=20
)

# In the training loop — call scheduler.step() AFTER optimizer.step()
for epoch in range(20):
    for X_batch, y_batch in loader:
        ...
        optimizer.step()
        scheduler.step()    # update lr
    print(f"lr: {scheduler.get_last_lr()}")
```

---

## 6.4 The Validation Loop

Always measure performance on held-out data to detect overfitting.

```python
def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss, correct = 0.0, 0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            pred  = model(X_batch)
            loss  = loss_fn(pred, y_batch)
            total_loss += loss.item()
            correct    += (pred.argmax(1) == y_batch).sum().item()
    avg_loss = total_loss / len(loader)
    accuracy = correct / len(loader.dataset)
    return avg_loss, accuracy
```

---

## 6.5 A Complete Training + Validation Script

```python
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

def train(model, train_loader, val_loader, epochs=30, device="cpu"):
    model.to(device)
    loss_fn   = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        # --- train ---
        model.train()
        train_loss = 0.0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            loss = loss_fn(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        scheduler.step()

        # --- validate ---
        val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)
        print(f"Epoch {epoch:2d} | "
              f"train_loss={train_loss/len(train_loader):.4f} | "
              f"val_loss={val_loss:.4f} | val_acc={val_acc:.3f}")
```

---

## 6.6 Saving and Loading Models

### Recommended: save state dict only

```python
# Save
torch.save(model.state_dict(), "model.pth")

# Load (must re-create the model architecture first)
model = MyModel(...)
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()
```

### Save full training checkpoint

```python
checkpoint = {
    "epoch":       epoch,
    "model_state": model.state_dict(),
    "optim_state": optimizer.state_dict(),
    "val_loss":    val_loss,
}
torch.save(checkpoint, "checkpoint.pth")

# Resume
ckpt = torch.load("checkpoint.pth", map_location="cpu")
model.load_state_dict(ckpt["model_state"])
optimizer.load_state_dict(ckpt["optim_state"])
start_epoch = ckpt["epoch"] + 1
```

---

## 6.7 Gradient Clipping

Prevents exploding gradients — common in RNNs and Transformers.

```python
optimizer.zero_grad()
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
```

---

## Knowledge Check

**Questions**
1. Why must `optimizer.zero_grad()` be called before `loss.backward()` and not after?
2. What is the practical difference between `Adam` and `AdamW`?
3. When should `scheduler.step()` be called — per batch or per epoch?
4. Why is `torch.no_grad()` used during validation but not during training?
5. What is the danger of using `torch.save(model, ...)` instead of `torch.save(model.state_dict(), ...)`?

**Problems**
1. Train a 3-layer MLP on `sklearn`'s `make_moons` dataset (1000 samples). Plot training and validation loss curves over 100 epochs.
2. Implement early stopping: halt training if validation loss does not improve for 5 consecutive epochs. Save the best-performing checkpoint.
3. Compare SGD (lr=0.1, momentum=0.9) vs AdamW (lr=1e-3) on MNIST. Which reaches 95% validation accuracy first?
4. Add gradient clipping (`max_norm=1.0`) to your training loop and visualize how gradient norms change per epoch before and after clipping.
