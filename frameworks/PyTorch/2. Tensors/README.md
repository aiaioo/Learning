# Module 2: Tensors

**Path:** Core Workflow — Data Pipeline

**Nodes taught here:** `torch.Tensor`, creation ops, math ops, indexing/reshaping, dtype/device, `torch.no_grad()`  
**Prerequisite modules:** [1. Quick Start](../1.%20Quick%20Start/README.md)

---

## 2.1 What Is a Tensor?

A `torch.Tensor` is a multi-dimensional array — the same concept as a NumPy `ndarray`, but with two key additions:
- It can live on a GPU for massive parallel computation.
- It can record operations so PyTorch can automatically compute gradients.

```python
import torch
import numpy as np

# NumPy array vs PyTorch tensor
a_np = np.array([[1.0, 2.0], [3.0, 4.0]])
a_t  = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

print(type(a_np))   # <class 'numpy.ndarray'>
print(type(a_t))    # <class 'torch.Tensor'>
print(a_t.shape)    # torch.Size([2, 2])
print(a_t.dtype)    # torch.float32
print(a_t.device)   # device(type='cpu')
```

---

## 2.2 Creating Tensors

### From data

```python
# From a Python list
x = torch.tensor([1, 2, 3])            # dtype inferred (torch.int64)
x = torch.tensor([1.0, 2.0, 3.0])     # dtype inferred (torch.float32)

# Explicit dtype
x = torch.tensor([1, 2, 3], dtype=torch.float32)
```

### Factory functions

```python
torch.zeros(3, 4)               # all zeros, shape (3,4)
torch.ones(3, 4)                # all ones
torch.full((3, 4), 7.0)        # all 7.0
torch.eye(4)                    # 4x4 identity matrix
torch.arange(0, 10, 2)         # tensor([0, 2, 4, 6, 8])
torch.linspace(0, 1, 5)        # tensor([0.00, 0.25, 0.50, 0.75, 1.00])
torch.rand(3, 4)                # uniform in [0, 1)
torch.randn(3, 4)               # standard normal N(0, 1)
torch.randint(0, 10, (3, 4))   # random integers in [0, 10)
```

### From NumPy (shared memory)

```python
import numpy as np
arr = np.array([1.0, 2.0, 3.0])
t = torch.from_numpy(arr)    # shares memory — changes in arr affect t
t2 = torch.tensor(arr)       # copies data — independent
```

---

## 2.3 Tensor Attributes

Every tensor has three essential attributes:

```python
x = torch.randn(2, 3, 4)
print(x.shape)    # torch.Size([2, 3, 4])
print(x.dtype)    # torch.float32
print(x.device)   # device(type='cpu')
```

**Common dtypes:**

| dtype | Description |
|-------|-------------|
| `torch.float32` (default) | 32-bit float — standard for training |
| `torch.float64` | 64-bit float — more precise, slower |
| `torch.float16` | 16-bit float — mixed-precision training |
| `torch.int64` (long) | 64-bit int — used for class labels, indices |
| `torch.bool` | Boolean — masks |

---

## 2.4 Indexing and Slicing

PyTorch indexing mirrors NumPy exactly.

```python
x = torch.arange(12).reshape(3, 4)
# tensor([[ 0,  1,  2,  3],
#         [ 4,  5,  6,  7],
#         [ 8,  9, 10, 11]])

print(x[0])          # first row:  tensor([0, 1, 2, 3])
print(x[:, 1])       # second column: tensor([1, 5, 9])
print(x[1, 2])       # scalar: tensor(6)
print(x[0:2, 1:3])  # 2x2 submatrix
```

**Boolean masking**

```python
x = torch.tensor([1.0, -2.0, 3.0, -4.0])
mask = x > 0
print(x[mask])   # tensor([1., 3.])
```

---

## 2.5 Reshaping

```python
x = torch.arange(12)           # shape: (12,)
x = x.reshape(3, 4)            # shape: (3, 4)
x = x.view(4, 3)               # same data, shape: (4, 3)  — requires contiguous memory
x = x.squeeze()                # remove all size-1 dims
x = x.unsqueeze(0)             # add a dim at position 0

# -1 means "infer this dimension"
x = torch.arange(24).reshape(2, -1, 4)   # shape: (2, 3, 4)

# Transposing
x = torch.randn(3, 4)
print(x.T.shape)                # (4, 3)
print(x.permute(1, 0).shape)   # (4, 3) — general n-dim transpose
```

---

## 2.6 Math Operations

```python
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])

# Element-wise
print(a + b)          # tensor([5., 7., 9.])
print(a * b)          # tensor([ 4., 10., 18.])
print(torch.exp(a))   # tensor([ 2.7183,  7.3891, 20.0855])

# Reductions
print(a.sum())        # tensor(6.)
print(a.mean())       # tensor(2.)
print(a.max())        # tensor(3.)

# Matrix operations
A = torch.randn(3, 4)
B = torch.randn(4, 5)
C = torch.matmul(A, B)   # or A @ B,  shape: (3, 5)

# Dot product
print(torch.dot(a, b))   # tensor(32.)
```

---

## 2.7 Moving Tensors Between Devices

```python
device = "cuda" if torch.cuda.is_available() else "cpu"

x = torch.randn(3, 3)           # on CPU
x_gpu = x.to(device)            # move to GPU (no-op if device='cpu')
x_gpu = x.cuda()                # CUDA shorthand

x_cpu = x_gpu.cpu()             # back to CPU
arr = x_cpu.numpy()             # to NumPy — only works on CPU tensors!
```

---

## 2.8 `torch.no_grad()` — Disabling Gradient Tracking

During inference you don't need gradients. Wrap the code in `torch.no_grad()` to save memory and speed up computation.

```python
model = ...  # some trained model
x = torch.randn(1, 10)

with torch.no_grad():
    output = model(x)    # no gradient graph is built
```

See [Module 3: Autograd](../3.%20Autograd/README.md) for why gradients are tracked in the first place.

---

## 2.9 In-place Operations

Operations suffixed with `_` modify tensors in-place:

```python
x = torch.zeros(3)
x.fill_(5.0)      # modifies x; returns x
x.add_(1.0)       # x is now [6., 6., 6.]
```

In-place operations can break the autograd graph — avoid them on tensors that require gradients.

---

## Knowledge Check

**Questions**
1. What is the difference between `torch.tensor(arr)` and `torch.from_numpy(arr)`?
2. When would you use `reshape` vs `view`? When can `view` fail?
3. What is the shape of `torch.randn(4, 1, 3).squeeze()`?
4. Why must a tensor be on CPU before calling `.numpy()`?
5. What does the `-1` in `x.reshape(2, -1)` mean?

**Problems**
1. Create a 5×5 matrix of random integers between 0 and 100. Extract only the values greater than 50 using boolean masking.
2. Create two matrices A (3×4) and B (4×2) of random floats. Compute C = A @ B and print C's shape and values.
3. Write a function `normalize(x)` that takes a 1-D float tensor and returns a tensor where each element has been transformed to have mean 0 and std 1.
4. Create a tensor `t` of shape (2, 3, 4). Use `permute` to rearrange it to shape (4, 2, 3). Verify with `.shape`.
5. Create a tensor on the available device (GPU/MPS/CPU) and verify its `.device` attribute.
