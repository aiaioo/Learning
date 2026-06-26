# Module 11: Production

**Path:** Production & Scale

**Nodes taught here:** `torch.compile`, mixed precision (`torch.cuda.amp`), `DistributedDataParallel`, experiment tracking, ONNX export, `torch.jit.script`  
**Prerequisite modules:** [6. Training Loop](../6.%20Training%20Loop/README.md), [8. Transfer Learning](../8.%20Transfer%20Learning/README.md)

---

## 11.1 `torch.compile` — Faster Execution

`torch.compile` (introduced in PyTorch 2.0) traces and compiles the model into optimized native code using TorchInductor. It typically delivers a 20–100% speed-up with a single line of code.

```python
import torch, torch.nn as nn

model = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 10))

# Compile once — subsequent calls are faster
model = torch.compile(model)

x = torch.randn(64, 512)
out = model(x)   # first call triggers compilation (one-time overhead)
```

Modes (trade compilation time for runtime speed):

```python
model = torch.compile(model, mode="default")      # balanced
model = torch.compile(model, mode="reduce-overhead")  # minimize overhead
model = torch.compile(model, mode="max-autotune") # longest compile, fastest runtime
```

`torch.compile` works transparently — save/load via `model.state_dict()` as usual.

---

## 11.2 Mixed Precision Training with `torch.cuda.amp`

Float16 tensors are half the size of float32, so you can fit larger batches and compute faster. `torch.cuda.amp` handles the precision automatically.

```python
import torch
from torch.cuda.amp import autocast, GradScaler

device    = "cuda"
model     = model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
scaler    = GradScaler()    # scales loss to prevent float16 underflow

for X, y in train_loader:
    X, y = X.to(device), y.to(device)
    optimizer.zero_grad()

    with autocast():                          # forward pass in float16
        pred = model(X)
        loss = loss_fn(pred, y)

    scaler.scale(loss).backward()             # backward in float16
    scaler.step(optimizer)                    # unscale and update
    scaler.update()                           # adjust scale factor
```

On a modern GPU, mixed precision typically delivers a 2–3× speed-up.

---

## 11.3 Distributed Data Parallel (DDP)

For multi-GPU training, `DistributedDataParallel` (DDP) is PyTorch's recommended approach. Each GPU runs its own process, computes gradients independently, and synchronizes via all-reduce.

```python
# Run with: torchrun --nproc_per_node=4 train.py

import torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

def main():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"

    model = MyModel().to(device)
    model = DDP(model, device_ids=[local_rank])

    # DistributedSampler ensures each GPU sees a unique subset
    sampler     = DistributedSampler(dataset)
    train_loader = DataLoader(dataset, batch_size=32, sampler=sampler)

    for epoch in range(epochs):
        sampler.set_epoch(epoch)   # shuffle differently each epoch
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            loss = loss_fn(model(X), y)
            optimizer.zero_grad(); loss.backward(); optimizer.step()

    dist.destroy_process_group()
```

---

## 11.4 Experiment Tracking with TensorBoard

TensorBoard lets you visualize training curves, model graphs, and more.

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter("runs/experiment_1")

for epoch in range(epochs):
    # ... train ...
    writer.add_scalar("Loss/train", train_loss, epoch)
    writer.add_scalar("Loss/val",   val_loss,   epoch)
    writer.add_scalar("Accuracy/val", val_acc,  epoch)

writer.add_graph(model, torch.randn(1, 3, 224, 224).to(device))
writer.close()

# Launch: tensorboard --logdir=runs
```

For Weights & Biases (more powerful, cloud-based):

```python
import wandb
wandb.init(project="my-project", config={"lr": 1e-3, "epochs": 50})
wandb.log({"train_loss": loss.item(), "val_acc": val_acc})
```

---

## 11.5 ONNX Export — Deploy Anywhere

ONNX (Open Neural Network Exchange) lets you run PyTorch models in other frameworks (TensorRT, ONNX Runtime, CoreML, TFLite).

```python
import torch

model.eval()
dummy_input = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    opset_version=17,
)

# Run with ONNX Runtime
import onnxruntime as ort
import numpy as np

sess = ort.InferenceSession("model.onnx")
out  = sess.run(["output"], {"input": dummy_input.numpy()})
```

---

## 11.6 TorchScript — Portable PyTorch Models

TorchScript compiles a model to a static graph that can be run without Python.

```python
model.eval()

# Method 1: tracing (run with example input)
scripted = torch.jit.trace(model, dummy_input)

# Method 2: scripting (parses Python source — handles control flow)
scripted = torch.jit.script(model)

scripted.save("model.pt")

# Load and run in C++ or Python
loaded = torch.jit.load("model.pt")
out    = loaded(dummy_input)
```

---

## 11.7 Performance Profiling

```python
from torch.profiler import profile, ProfilerActivity

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
) as prof:
    with torch.no_grad():
        model(dummy_input.to(device))

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
prof.export_chrome_trace("trace.json")  # open in chrome://tracing
```

---

## 11.8 Putting It All Together — Production Training Template

```python
import torch, torch.nn as nn, os
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter

device  = "cuda" if torch.cuda.is_available() else "cpu"
model   = torch.compile(MyModel().to(device))
scaler  = GradScaler()
writer  = SummaryWriter()
best_val_loss = float("inf")

for epoch in range(epochs):
    model.train()
    for X, y in train_loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        with autocast():
            loss = loss_fn(model(X), y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update()

    val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)
    writer.add_scalar("val_loss", val_loss, epoch)
    writer.add_scalar("val_acc",  val_acc,  epoch)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "best.pth")
```

---

## Knowledge Check

**Questions**
1. What does `torch.compile` do under the hood and what is the one-time cost?
2. Why is a `GradScaler` needed when using `autocast()`?
3. What is `DistributedSampler` for and why must you call `sampler.set_epoch(epoch)`?
4. What is the difference between `torch.jit.trace` and `torch.jit.script`? When does tracing fail?
5. Why export to ONNX instead of using TorchScript for deployment?

**Problems**
1. Benchmark `torch.compile` on your CNN from Module 7: measure wall-clock time per epoch with and without `torch.compile`. Report the speed-up.
2. Enable mixed precision in your Module 6 training loop. Verify that loss values match the float32 version and that training is faster.
3. Set up a TensorBoard experiment for Module 8 transfer learning. Log train/val loss, val accuracy, and learning rate per epoch. Open TensorBoard and screenshot the curves.
4. Export the trained ResNet-18 from Module 8 to ONNX and verify that ONNX Runtime produces predictions within 1e-4 of PyTorch on a test batch.
