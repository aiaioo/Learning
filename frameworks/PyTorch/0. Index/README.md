# PyTorch Course — Index

A complete, structured course for mastering PyTorch — from tensors to production deployment.

---

## How to Use This Course

Each module is self-contained with:
- Runnable code examples with explanations
- Cross-links to related modules
- Questions and programming problems at the end

Follow the **recommended path** below if you're starting from scratch. Jump to any module if you already know the prerequisites.

---

## Recommended Learning Paths

```
PATH A — Core Workflow (everyone starts here)
Module 1 → Module 2 → Module 3 → Module 4 → Module 6

PATH B — Data Pipeline (run alongside Path A)
Module 2 → Module 5

PATH C — Computer Vision
Path A + Path B → Module 7 → Module 8

PATH D — NLP & Sequence Models
Path A → Module 9 → Module 10

PATH E — Production
Path A → Module 11
```

---

## Module List

| # | Module | Topics | Prerequisites |
|---|--------|--------|---------------|
| [1](../1.%20Quick%20Start/README.md) | **Quick Start** | Installation, device setup, first tensor, first model, first training run | None |
| [2](../2.%20Tensors/README.md) | **Tensors** | `torch.Tensor`, creation, indexing, reshaping, math ops, device transfer, `no_grad` | Module 1 |
| [3](../3.%20Autograd/README.md) | **Autograd** | `requires_grad`, computational graph, `.backward()`, `.grad`, custom autograd functions | Module 2 |
| [4](../4.%20Neural%20Networks/README.md) | **Neural Networks** | `nn.Module`, `nn.Linear`, activations, dropout, normalization, loss functions | Module 3 |
| [5](../5.%20Data%20Pipeline/README.md) | **Data Pipeline** | `Dataset`, `DataLoader`, `torchvision.transforms`, built-in datasets, custom image datasets | Modules 2, 4 |
| [6](../6.%20Training%20Loop/README.md) | **Training Loop** | 5-step loop, `SGD`/`Adam`/`AdamW`, LR schedulers, validation, save/load, gradient clipping | Modules 4, 5 |
| [7](../7.%20Computer%20Vision/README.md) | **Computer Vision** | `Conv2d`, `MaxPool2d`, CNN architecture, `BatchNorm2d`, residual connections | Modules 5, 6 |
| [8](../8.%20Transfer%20Learning/README.md) | **Transfer Learning** | `torchvision.models`, freezing layers, fine-tuning, `ImageFolder` | Module 7 |
| [9](../9.%20Sequence%20Models%20and%20NLP/README.md) | **Sequence Models & NLP** | `nn.Embedding`, `nn.RNN`, `nn.LSTM`, `nn.GRU`, variable-length sequences, language model | Module 6 |
| [10](../10.%20Transformers/README.md) | **Transformers** | `MultiheadAttention`, `TransformerEncoder`, positional encoding, classifier, LM | Module 9 |
| [11](../11.%20Production/README.md) | **Production** | `torch.compile`, mixed precision, DDP, TensorBoard, ONNX export, TorchScript, profiling | Modules 6, 8 |

---

## Dependency Map (Condensed)

```
                      ┌─────────────────┐
                      │   1. Quick Start │
                      └────────┬────────┘
                               │
                    ┌──────────▼──────────┐
                    │     2. Tensors       │
                    └──────┬──────┬───────┘
                           │      │
               ┌───────────▼──┐   └──────────────┐
               │  3. Autograd  │               5. Data Pipeline
               └──────┬───────┘                    │
                      │                            │
           ┌──────────▼──────────┐                 │
           │  4. Neural Networks  │                 │
           └──────┬──────────────┘                 │
                  │                                │
         ┌────────▼────────────────────────────────┘
         │
   ┌─────▼──────────────┐
   │   6. Training Loop  │
   └──┬────────┬─────────┘
      │        │
      │    ┌───▼──────────────────┐
      │    │  7. Computer Vision   │
      │    └────┬─────────────────┘
      │         │
      │    ┌────▼─────────────────┐
      │    │  8. Transfer Learning │
      │    └────┬─────────────────┘
      │         │
 ┌────▼─────────▼──────────────────────────┐
 │          11. Production                  │
 └──────────────────────────────────────────┘
      │
      │
   ┌──▼────────────────────────────┐
   │  9. Sequence Models & NLP      │
   └──────┬────────────────────────┘
          │
   ┌──────▼────────────────────────┐
   │  10. Transformers              │
   └───────────────────────────────┘
```

---

## External Resources

See [SOURCES.tsv](../SOURCES.tsv) for all referenced sources. Key links:

- **Official Docs:** [docs.pytorch.org](https://docs.pytorch.org/)
- **Official Tutorials:** [docs.pytorch.org/tutorials](https://docs.pytorch.org/tutorials/beginner/basics/intro.html)
- **Beginner Exercises:** [learnpytorch.io](https://www.learnpytorch.io/) · [mrdbourke/pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning)
- **Interview Problems:** [TorchLeet](https://github.com/Exorust/TorchLeet) (75 problems, Basic → Expert)
- **Open-Source Examples:** [pytorch/examples](https://github.com/pytorch/examples) · [huggingface/transformers](https://github.com/huggingface/transformers)
- **Dependency Graph:** [DEPENDENCIES.md](../DEPENDENCIES.md)
