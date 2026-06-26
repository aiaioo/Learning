# Teach-me

**Teach-me** is a Claude skill that builds a complete, structured course for any programming framework or library — automatically. Given a single parameter (the name of the framework), it researches sources, constructs a dependency graph of every API concept that needs to be learned, plans teaching paths through that graph, and writes a full set of numbered markdown modules with runnable code examples, explanations, and exercises.

The skill is defined in [SKILL.md](./SKILL.md). The first course it produced — on PyTorch — lives in the [PyTorch/](./PyTorch/) folder.

---

## Using the Skill

Install the skill file to make it available in any Claude Code session:

```bash
# Project-level (available in this repo only)
cp SKILL.md .claude/skills/teach-me.md

# Global (available in all your projects)
cp SKILL.md ~/.claude/skills/teach-me.md
```

Then invoke it with:

```
/teach-me PyTorch
/teach-me FastAPI
/teach-me LangChain
```

Claude will build the entire course autonomously inside a new folder named after the framework.

---

## What It Produces

For every framework, the skill creates:

```
<Framework>/
├── SOURCES.tsv          # curated references, categorised by type
├── DEPENDENCIES.md      # full API dependency graph + ranked node list + teaching paths
├── 0. Index/
│   ├── README.md        # course map, all paths, full module table
│   └── module.json
├── 1. Quick Start/
│   ├── README.md        # install, first runnable program
│   └── module.json
├── 2. <Topic>/
│   ├── README.md        # examples → explanations → knowledge check
│   └── module.json
└── ...
```

Each `README.md` is a self-contained teaching document. Each `module.json` is a machine-readable representation of the same module — useful for building study apps, flashcard generators, or progress trackers on top of the course content.

---

## How It Works — The Five Stages

### Stage 1 — Create the Course Folder

The skill immediately creates a folder named after the framework. Everything that follows is stored inside it, so the course can be version-controlled alongside the skill itself.

---

### Stage 2 — Research and Source Classification

Before writing a single line of course content, the skill searches the web in parallel for five categories of source:

| Type | What it looks for | Purpose |
|------|-------------------|---------|
| **a** | Official homepage / docs | Authoritative API reference |
| **b** | Short, easy exercises with known answers | Building familiarity with individual classes and functions |
| **c** | Nuanced problems requiring deeper understanding | Revealing how components interact |
| **d** | Open-source projects built with the framework | Showing what "mastery" looks like in practice |
| **e** | Existing courses (Coursera, Udemy, university) | Understanding how human instructors sequence topics |

All sources are saved to `SOURCES.tsv`. Here is a sample of what that file looks like for the [PyTorch course](./PyTorch/SOURCES.tsv):

```
URL                                              Description                              Classification
https://pytorch.org/                             Official PyTorch homepage                a
https://docs.pytorch.org/tutorials/...           Official "Learn the Basics" series       a, e
https://github.com/Exorust/TorchLeet             75 interview problems (Basic→Expert)     b, c
https://cs230.stanford.edu/blog/pytorch/         Stanford CS230 PyTorch reference         b, c
https://github.com/pytorch/examples              Official curated PyTorch examples        d
https://github.com/huggingface/transformers      Transformers library built on PyTorch    d
https://www.learnpytorch.io/                     Zero to Mastery course (10 chapters)     e
```

The skill fetches and reads each source, extracting the problem statements, API features used, and the ordering that existing courses follow. If key sources are missing, it asks the learner for pointers before proceeding.

---

### Stage 3 — Building the Dependency Graph

This is the core intellectual step. The skill analyses the problems found in sources (b) and (c) and maps out every API concept — every class, method, constructor, and module — as a node in a directed graph. An edge from node A to node B means "you must understand A before you can learn B."

The graph has a natural level structure. Concepts with no prerequisites are **root nodes**; concepts that depend on everything else are **leaves**.

The [PyTorch dependency graph](./PyTorch/DEPENDENCIES.md) has seven levels:

**Root nodes** — things you can learn with zero prior PyTorch knowledge:

| Node | What It Is |
|------|-----------|
| `torch.Tensor` | Core n-dimensional array; everything else depends on this |
| `torch.device` | CPU/GPU abstraction |

**Level 1** — depend only on root nodes:

| Node | Depends On |
|------|-----------|
| math ops (`+`, `@`, `torch.matmul`, …) | `torch.Tensor` |
| creation ops (`torch.zeros`, `torch.randn`, …) | `torch.Tensor` |
| indexing, reshaping (`view`, `reshape`, `permute`, …) | `torch.Tensor` |
| `.to(device)` / `.cuda()` | `torch.Tensor`, `torch.device` |

**Level 2** — depend on Level 1:

| Node | Depends On |
|------|-----------|
| `torch.autograd` / `requires_grad` | `torch.Tensor`, math ops |
| `.backward()` | `torch.autograd` |
| `torch.utils.data.Dataset` | `torch.Tensor` |
| `torch.utils.data.DataLoader` | `Dataset` |

**Level 3** — depend on Level 2:

| Node | Depends On |
|------|-----------|
| `torch.nn.Module` | `torch.autograd`, `torch.Tensor` |
| `nn.Linear`, `nn.ReLU`, `nn.Dropout`, … | `nn.Module` |
| Loss functions (`CrossEntropyLoss`, `MSELoss`, …) | `nn.Module` |
| `torchvision.transforms` | `Dataset` |

The graph continues through four more levels, ending at advanced leaves like `torch.compile`, `DistributedDataParallel`, and `LoRA / fine-tuning` at Level 7 — each of which requires nearly every other node to be understood first.

#### Node Ranking by Usefulness

Alongside the graph, the skill ranks every node by how many downstream nodes (direct and transitive) depend on it. This is used to decide teaching priority — more influential nodes are taught earlier, and revisited more often. For PyTorch the top five are:

1. `torch.Tensor` — every computation depends on it
2. `torch.autograd` — required by `nn.Module` and all training
3. `torch.nn.Module` — base class for every layer and model
4. The Training Loop — the beating heart of every ML project
5. `DataLoader` / `Dataset` — required to feed any real data

#### Teaching Paths

Finally, the skill carves the graph into **teaching paths** — vertical slices from a root node to a specific leaf. Each path introduces only the concepts needed to reach its destination, and shared prefixes between paths naturally revisit important concepts multiple times, strengthening retention.

For PyTorch, five paths were identified:

```
PATH A — Core Workflow (everyone starts here)
torch.Tensor → math ops → autograd → nn.Module → Linear/ReLU → Loss → Optimizer → Training Loop → Save/Load

PATH B — Data Pipeline
torch.Tensor → Dataset → DataLoader → Transforms → Custom Dataset → torchvision.datasets

PATH C — Computer Vision
(A + B) → Conv2d → MaxPool2d → CNN Architecture → torchvision.models → Transfer Learning

PATH D — NLP & Sequence Models
(A + B) → Embedding → LSTM → Attention → Transformer → Text Pipeline

PATH E — Production & Scale
(A) → torch.compile → Mixed Precision → DDP → Experiment Tracking → Deployment
```

Notice that `torch.Tensor`, `nn.Module`, and the Training Loop appear at the start of every path. Encountering them from multiple angles — regression in Path A, image batching in Path C, token sequences in Path D — is intentional: it is how deep understanding develops.

---

### Stage 4 — Writing the Teaching Modules

Each teaching path becomes one or more numbered module folders. The skill creates modules in dependency order: a module is only written after all its prerequisites have been written. Each module focuses on the nodes that are **new** in that path (not yet covered by earlier modules), plus the terminal node of the path.

Every module contains two files:

**`README.md`** — the teaching document, structured as:
- Header: path name, nodes taught here, prerequisites (with links to their modules)
- One section per new node: a short runnable code snippet first, then a detailed explanation
- Links to sibling modules for nodes that appear in this path but are explained elsewhere
- A Knowledge Check: 4–5 conceptual questions + 4 programming problems of increasing difficulty

**`module.json`** — a machine-readable version of the same module, recording the title, path, prerequisites, all nodes taught, sections, and cross-links.

The [PyTorch course](./PyTorch/) has 11 content modules:

| Module | Nodes Introduced | Path |
|--------|-----------------|------|
| [1. Quick Start](./PyTorch/1.%20Quick%20Start/README.md) | installation, `torch.Tensor` (intro), first training run | A |
| [2. Tensors](./PyTorch/2.%20Tensors/README.md) | all creation ops, indexing, reshaping, math, device transfer | A, B |
| [3. Autograd](./PyTorch/3.%20Autograd/README.md) | `requires_grad`, `.backward()`, `.grad`, custom `Function` | A |
| [4. Neural Networks](./PyTorch/4.%20Neural%20Networks/README.md) | `nn.Module`, `nn.Linear`, activations, Dropout, BatchNorm, loss functions | A |
| [5. Data Pipeline](./PyTorch/5.%20Data%20Pipeline/README.md) | `Dataset`, `DataLoader`, `torchvision.transforms`, `ImageFolder` | B |
| [6. Training Loop](./PyTorch/6.%20Training%20Loop/README.md) | 5-step loop, SGD/Adam/AdamW, LR schedulers, checkpointing, grad clipping | A+B convergence |
| [7. Computer Vision](./PyTorch/7.%20Computer%20Vision/README.md) | `Conv2d`, `MaxPool2d`, `BatchNorm2d`, CNN architecture, residual blocks | C |
| [8. Transfer Learning](./PyTorch/8.%20Transfer%20Learning/README.md) | `torchvision.models`, freezing, fine-tuning | C |
| [9. Sequence Models & NLP](./PyTorch/9.%20Sequence%20Models%20and%20NLP/README.md) | `nn.Embedding`, `nn.RNN`, `nn.LSTM`, `nn.GRU`, packing | D |
| [10. Transformers](./PyTorch/10.%20Transformers/README.md) | `MultiheadAttention`, `TransformerEncoder`, positional encoding | D |
| [11. Production](./PyTorch/11.%20Production/README.md) | `torch.compile`, AMP, DDP, TensorBoard, ONNX, TorchScript | E |

As an example of what a module looks like, here is the opening of the code-first teaching style used throughout — from [Module 3: Autograd](./PyTorch/3.%20Autograd/README.md):

```python
x = torch.tensor(4.0, requires_grad=True)
y = x ** 3            # y = x^3

y.backward()          # dy/dx = 3x^2 = 3*16 = 48
print(x.grad)         # tensor(48.)
```

The example comes first — something the learner can copy, run, and observe. The explanation of *why* it works follows.

---

### Stage 5 — The Index

The last thing the skill creates is `0. Index/README.md` — a navigation document linking to every module, displaying the full module table, the recommended learning paths, and an ASCII dependency diagram of the modules themselves. The [PyTorch index](./PyTorch/0.%20Index/README.md) is the right place to start if you want to explore that course.

---

## The PyTorch Course

The course built during the first run of this skill is at [PyTorch/](./PyTorch/). It covers PyTorch from first principles to production deployment across 11 modules and five learning paths. Start at [PyTorch/0. Index/README.md](./PyTorch/0.%20Index/README.md).
