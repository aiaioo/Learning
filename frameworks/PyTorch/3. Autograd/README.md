# Module 3: Autograd

**Path:** Core Workflow

**Nodes taught here:** `requires_grad`, computational graph, `.backward()`, `.grad`, `torch.autograd.Function`  
**Prerequisite modules:** [2. Tensors](../2.%20Tensors/README.md)

---

## 3.1 Why Automatic Differentiation?

Training a neural network means adjusting millions of parameters to minimize a loss. That requires computing the gradient of the loss with respect to every parameter. Doing this by hand is infeasible. PyTorch's `autograd` engine records every operation on tensors that have `requires_grad=True` and then computes all gradients automatically with a single call to `.backward()`.

---

## 3.2 `requires_grad` — Turning On Gradient Tracking

```python
import torch

x = torch.tensor(3.0, requires_grad=True)
print(x.requires_grad)   # True

# Tensors created from requires_grad=True tensors also track ops
y = x ** 2               # y = x^2
print(y.requires_grad)   # True
print(y.grad_fn)         # <PowBackward0 object>
```

By default, tensors created with `torch.tensor(...)` have `requires_grad=False`. Model parameters (inside `nn.Module`) automatically have `requires_grad=True`.

---

## 3.3 The Computational Graph

Every time you apply an operation to a `requires_grad` tensor, PyTorch builds a directed acyclic graph (DAG) recording:
- The operation performed
- The inputs it received
- The function needed to compute its gradient (stored as `grad_fn`)

```python
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0, requires_grad=True)

c = a * b     # c = ab,  grad_fn=MulBackward0
d = c + b     # d = ab + b, grad_fn=AddBackward0
e = d ** 2    # e = (ab+b)^2, grad_fn=PowBackward0
```

The DAG is built **dynamically** — it is recreated on every forward pass. This is PyTorch's "eager" execution model, which makes debugging straightforward (plain Python control flow works).

---

## 3.4 `.backward()` — Computing Gradients

Calling `.backward()` on a scalar tensor triggers backpropagation through the DAG, accumulating gradients in the `.grad` attribute of every leaf tensor.

```python
x = torch.tensor(4.0, requires_grad=True)
y = x ** 3            # y = x^3

y.backward()          # dy/dx = 3x^2 = 3*16 = 48
print(x.grad)         # tensor(48.)
```

**Gradients accumulate** — calling `.backward()` again adds to `.grad` rather than replacing it. Always zero gradients before a new backward pass (which is what `optimizer.zero_grad()` does in the training loop).

```python
x = torch.tensor(2.0, requires_grad=True)
for _ in range(3):
    y = x ** 2
    y.backward()
print(x.grad)   # tensor(12.)  — 4 + 4 + 4, not just 4!
```

---

## 3.5 Gradients of Multi-Variable Functions

```python
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = (x ** 2).sum()   # y = x0^2 + x1^2 + x2^2

y.backward()
print(x.grad)   # tensor([2., 4., 6.])  — dy/dxi = 2*xi
```

For non-scalar outputs, you must supply a `gradient` argument (a tensor of the same shape acting as the upstream gradient):

```python
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x ** 2           # vector output
y.backward(torch.ones_like(y))   # sum(dy/dx)
print(x.grad)        # tensor([2., 4., 6.])
```

---

## 3.6 Detaching from the Graph

Sometimes you want a tensor's value without gradient tracking — for example, when logging metrics or when passing predictions to NumPy.

```python
x = torch.tensor(5.0, requires_grad=True)
y = x ** 2

# .detach() returns a new tensor with no grad_fn
y_val = y.detach()
print(y_val.requires_grad)   # False

# .item() extracts a Python scalar (also detaches)
print(y.item())              # 25.0
```

---

## 3.7 `torch.no_grad()` and `torch.inference_mode()`

```python
x = torch.tensor(3.0, requires_grad=True)

with torch.no_grad():
    y = x ** 2      # no grad_fn created
    print(y.requires_grad)   # False

# inference_mode is slightly faster — use during evaluation
with torch.inference_mode():
    y = x ** 2
```

---

## 3.8 Custom Autograd Functions

You can extend autograd with custom forward/backward logic by subclassing `torch.autograd.Function`.

```python
import torch

class Square(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)   # save tensors needed in backward
        return x ** 2

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return grad_output * 2 * x   # chain rule: d(x^2)/dx * upstream grad

# Use it like any other op:
x = torch.tensor(3.0, requires_grad=True)
y = Square.apply(x)
y.backward()
print(x.grad)   # tensor(6.)  — 2*3 = 6
```

Custom functions are useful when you implement an operation not expressible in standard PyTorch ops, or when you want a more memory-efficient backward pass.

---

## Knowledge Check

**Questions**
1. What does `requires_grad=True` tell PyTorch to do?
2. What information is stored in `grad_fn`?
3. Why must you call `optimizer.zero_grad()` before `.backward()` in a training loop?
4. What is the difference between `.detach()` and `torch.no_grad()`?
5. When must you pass a `gradient` argument to `.backward()`?

**Problems**
1. Implement gradient descent by hand (without `torch.optim`) to minimize f(x) = (x - 5)^2. Starting from x=0, update x ← x - lr * x.grad for 50 steps and print the final x value.
2. For z = sin(x^2 + y^2) at x=1, y=1, use autograd to compute ∂z/∂x and ∂z/∂y. Verify analytically.
3. Write a custom `torch.autograd.Function` for the sigmoid function σ(x) = 1/(1+e^{-x}) with its exact backward formula dσ/dx = σ(x)(1 - σ(x)). Verify it against `torch.sigmoid`.
4. Demonstrate the gradient accumulation bug: loop 3 times computing y=x^2 and calling y.backward() without zeroing the gradient. Show what x.grad contains.
