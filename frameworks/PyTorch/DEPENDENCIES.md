# PyTorch Dependency Graph

Nodes are the specific classes, functions, and modules learners must master. Edges point **from prerequisite → dependent** (you must know the source before learning the target). Root nodes have no incoming edges.

---

## Root Nodes (No Prerequisites)

| Node | What It Is |
|------|-----------|
| `torch.Tensor` | Core n-dimensional array; every PyTorch computation starts here |
| `torch.device` | CPU/GPU device abstraction |
| `torch.Size` / scalar types | Shape and dtype awareness |

---

## Level 1 → Depend on Root Nodes

| Node | Depends On |
|------|-----------|
| `torch` math ops (`+`, `@`, `torch.matmul`, `torch.sum`, `torch.mean`, …) | `torch.Tensor` |
| `torch.Tensor` creation (`torch.zeros`, `torch.ones`, `torch.randn`, `torch.arange`, `torch.linspace`) | `torch.Tensor` |
| `torch.Tensor` indexing, slicing, reshaping (`view`, `reshape`, `squeeze`, `unsqueeze`, `permute`) | `torch.Tensor` |
| `.to(device)` / `.cuda()` / `.cpu()` | `torch.Tensor`, `torch.device` |
| `torch.no_grad()` | `torch.Tensor` |

---

## Level 2 → Depend on Level 1

| Node | Depends On |
|------|-----------|
| `torch.autograd` / `requires_grad` | `torch.Tensor`, math ops |
| `.backward()` | `torch.autograd` |
| `.grad` attribute | `.backward()` |
| `torch.autograd.Function` (custom) | `.backward()`, `torch.autograd` |
| `torch.utils.data.Dataset` | `torch.Tensor` |
| `torch.utils.data.DataLoader` | `torch.utils.data.Dataset` |

---

## Level 3 → Depend on Level 2

| Node | Depends On |
|------|-----------|
| `torch.nn.Module` | `torch.autograd`, `torch.Tensor` |
| `torch.nn.Parameter` | `torch.nn.Module`, `torch.autograd` |
| `torch.nn.Sequential` | `torch.nn.Module` |
| `torch.nn.Linear` | `torch.nn.Module` |
| `torch.nn.ReLU`, `Sigmoid`, `Tanh`, `GELU` | `torch.nn.Module` |
| `torch.nn.Dropout` | `torch.nn.Module` |
| `torch.nn.BatchNorm1d`, `BatchNorm2d`, `LayerNorm` | `torch.nn.Module` |
| Loss functions (`MSELoss`, `CrossEntropyLoss`, `BCELoss`, `NLLLoss`) | `torch.nn.Module` |
| `torchvision.transforms` / `v2` | `torch.utils.data.Dataset` |

---

## Level 4 → Depend on Level 3

| Node | Depends On |
|------|-----------|
| `torch.optim.SGD` | `torch.nn.Module`, `torch.autograd` |
| `torch.optim.Adam`, `AdamW`, `RMSprop` | `torch.nn.Module`, `torch.autograd` |
| `optimizer.zero_grad()` / `optimizer.step()` | `torch.optim.SGD` / `torch.optim.Adam` |
| **Training Loop** (forward → loss → zero_grad → backward → step) | `torch.nn.Module`, Loss functions, Optimizers, `DataLoader` |
| `model.train()` / `model.eval()` | `torch.nn.Module` |
| `torch.nn.Conv2d`, `Conv1d` | `torch.nn.Module` |
| `torch.nn.MaxPool2d`, `AvgPool2d` | `torch.nn.Conv2d` |
| `torch.nn.Flatten` | `torch.nn.Module` |
| `torch.nn.Embedding` | `torch.nn.Module` |

---

## Level 5 → Depend on Level 4

| Node | Depends On |
|------|-----------|
| `torch.save` / `torch.load` | Training Loop, `torch.nn.Module` |
| `model.state_dict()` / `model.load_state_dict()` | `torch.nn.Module` |
| `torchvision.datasets` (`MNIST`, `CIFAR10`, `ImageFolder`) | `torch.utils.data.Dataset`, `torchvision.transforms` |
| **CNN Architecture** (stacked Conv2d + pooling + Linear) | `torch.nn.Conv2d`, `MaxPool2d`, `Flatten`, `Linear` |
| `torch.nn.RNN`, `LSTM`, `GRU` | `torch.nn.Module`, `Embedding` |
| `torch.nn.MultiheadAttention` | `torch.nn.Module`, `Embedding` |
| Learning rate schedulers (`StepLR`, `CosineAnnealingLR`) | Optimizers, Training Loop |

---

## Level 6 → Depend on Level 5

| Node | Depends On |
|------|-----------|
| `torchvision.models` (ResNet, VGG, EfficientNet…) | CNN Architecture, `torch.nn.Module` |
| **Transfer Learning** (freeze layers, fine-tune) | `torchvision.models`, Training Loop |
| **Custom Dataset** (`__len__`, `__getitem__`) | `torch.utils.data.Dataset`, `torchvision.transforms` |
| **Text classification pipeline** | `Embedding`, `LSTM` or `MultiheadAttention`, Training Loop |
| **Transformer** (`nn.TransformerEncoder`, `nn.TransformerDecoder`) | `MultiheadAttention`, `LayerNorm`, Training Loop |
| `torch.nn.functional` (F.softmax, F.relu, F.cross_entropy…) | `torch.nn.Module` |

---

## Level 7 → Advanced (Depend on Level 6)

| Node | Depends On |
|------|-----------|
| `torch.compile` | Training Loop, `torch.nn.Module` |
| `torch.cuda.amp` / `GradScaler` (mixed precision) | Training Loop, Optimizers |
| `torch.nn.parallel.DistributedDataParallel` (DDP) | Training Loop, `torch.distributed` |
| **Experiment Tracking** (tensorboard, wandb) | Training Loop |
| **Model Deployment** (TorchServe / ONNX export) | `torch.save`, `torch.nn.Module` |
| **Generative Models** (VAE, GAN, Diffusion) | CNN Architecture, Training Loop, Custom Dataset |
| **LoRA / Fine-tuning** | Transfer Learning, `torch.nn.Parameter` |

---

## Teaching Paths

Each path traces a vertical slice from root to a specific advanced skill. Paths share common prefixes (teaching shared nodes multiple times strengthens retention).

```
PATH A — Core Workflow (Everyone starts here)
torch.Tensor → math ops → autograd → nn.Module → Linear/ReLU → Loss → Optimizer → Training Loop → Save/Load

PATH B — Data Pipeline
torch.Tensor → Dataset → DataLoader → Transforms → Custom Dataset → torchvision.datasets

PATH C — Computer Vision
(PATH A + PATH B) → Conv2d → MaxPool2d → CNN Architecture → torchvision.models → Transfer Learning

PATH D — NLP & Sequence Models
(PATH A + PATH B) → Embedding → LSTM → Attention → Transformer → Text Pipeline

PATH E — Production & Scale
(PATH A) → torch.compile → mixed precision → DDP → Experiment Tracking → Deployment
```

---

## Node Ordering by Usefulness

Ranked by how many downstream nodes (direct + transitive) depend on each node:

1. `torch.Tensor` — everything depends on it
2. `torch.autograd` / `requires_grad` — required by nn.Module and all training
3. `torch.nn.Module` — base class for all layers and models
4. Training Loop — the beating heart of every ML project
5. `DataLoader` / `Dataset` — required to feed any real data
6. `torch.optim.Adam` / `SGD` — required for every training run
7. Loss functions — required for every training run
8. `torch.nn.Linear` — most common layer
9. `torch.nn.Conv2d` — required for all vision tasks
10. `torchvision.transforms` — required for all vision data pipelines
11. `torch.save` / `model.state_dict()` — required for persisting any work
12. `torchvision.models` — required for transfer learning
13. `torch.nn.Embedding` — required for NLP
14. `torch.nn.LSTM` / `RNN` / `GRU` — required for sequences
15. `torch.nn.MultiheadAttention` / Transformer — required for modern NLP / ViT
16. `torch.compile` — performance optimization
17. `GradScaler` / mixed precision — performance optimization
18. DDP / distributed — multi-GPU training
19. Generative Models (VAE, GAN) — specialized
20. LoRA / fine-tuning — specialized
