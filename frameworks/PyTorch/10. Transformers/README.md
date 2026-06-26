# Module 10: Transformers

**Path:** NLP & Sequence Models

**Nodes taught here:** `nn.MultiheadAttention`, `nn.TransformerEncoderLayer`, `nn.TransformerEncoder`, positional encoding, Transformer for classification and generation  
**Prerequisite modules:** [9. Sequence Models and NLP](../9.%20Sequence%20Models%20and%20NLP/README.md)

---

## 10.1 Why Transformers?

RNNs process sequences step-by-step — they can't parallelize over sequence length and struggle to capture long-range dependencies. Transformers solve both problems using **self-attention**: every token attends to every other token simultaneously, capturing dependencies regardless of distance, and the computation is fully parallelizable.

---

## 10.2 Scaled Dot-Product Attention

Given queries (Q), keys (K), and values (V):

```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
```

```python
import torch, torch.nn.functional as F, math

def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k  = Q.size(-1)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)  # (batch, heads, q_len, k_len)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    return weights @ V, weights

Q = torch.randn(2, 8, 10, 64)   # (batch, heads, seq_len, d_k)
K = torch.randn(2, 8, 10, 64)
V = torch.randn(2, 8, 10, 64)
out, weights = scaled_dot_product_attention(Q, K, V)
print(out.shape)      # (2, 8, 10, 64)
print(weights.shape)  # (2, 8, 10, 10)
```

---

## 10.3 `nn.MultiheadAttention`

PyTorch's built-in multi-head attention module.

```python
import torch, torch.nn as nn

mha = nn.MultiheadAttention(
    embed_dim=256,
    num_heads=8,        # embed_dim must be divisible by num_heads
    dropout=0.1,
    batch_first=True,   # (batch, seq, embed) instead of (seq, batch, embed)
)

# query, key, value — for self-attention, all three are the same
x          = torch.randn(4, 20, 256)   # (batch, seq_len, embed_dim)
out, attn  = mha(x, x, x)             # (4, 20, 256) and (4, 20, 20) attention weights
print(out.shape)    # torch.Size([4, 20, 256])
print(attn.shape)   # torch.Size([4, 20, 20])
```

### Causal mask (for language modeling — no attending to future tokens)

```python
seq_len = 20
causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
out, _ = mha(x, x, x, attn_mask=causal_mask)
```

---

## 10.4 `nn.TransformerEncoderLayer`

A single Transformer encoder block: multi-head self-attention → LayerNorm → FFN → LayerNorm.

```python
encoder_layer = nn.TransformerEncoderLayer(
    d_model=256,          # embedding dimension
    nhead=8,              # attention heads
    dim_feedforward=1024, # FFN hidden size (typically 4 * d_model)
    dropout=0.1,
    activation="gelu",    # or "relu"
    batch_first=True,
    norm_first=True,      # Pre-LN (better stability than Post-LN)
)

x   = torch.randn(4, 20, 256)
out = encoder_layer(x)
print(out.shape)   # torch.Size([4, 20, 256])
```

---

## 10.5 `nn.TransformerEncoder` — Stacking Layers

```python
encoder = nn.TransformerEncoder(
    encoder_layer=nn.TransformerEncoderLayer(d_model=256, nhead=8, batch_first=True),
    num_layers=6,
    norm=nn.LayerNorm(256),   # final normalization
)

x   = torch.randn(4, 20, 256)
out = encoder(x)
print(out.shape)   # torch.Size([4, 20, 256])
```

---

## 10.6 Positional Encoding

Transformers have no built-in notion of token order. We add sinusoidal positional encodings to the embeddings.

```python
import torch, math, torch.nn as nn

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])
```

---

## 10.7 Transformer Text Classifier

```python
class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, d_model=128, nhead=4, num_layers=3,
                 num_classes=2, max_len=512, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_enc   = PositionalEncoding(d_model, max_len, dropout)
        self.encoder   = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, nhead, d_model*4,
                                       dropout=dropout, batch_first=True, norm_first=True),
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )
        self.cls_head  = nn.Linear(d_model, num_classes)

    def forward(self, x, padding_mask=None):
        # x: (batch, seq_len) token IDs
        emb = self.pos_enc(self.embedding(x))          # (batch, seq, d_model)
        enc = self.encoder(emb, src_key_padding_mask=padding_mask)  # (batch, seq, d_model)
        cls = enc[:, 0]                                 # use [CLS] token (position 0)
        return self.cls_head(cls)

model = TransformerClassifier(vocab_size=10000, num_classes=2)
x = torch.randint(1, 10000, (8, 128))  # batch of 8, seq len 128
print(model(x).shape)   # torch.Size([8, 2])
```

---

## 10.8 Transformer Language Model (Decoder)

```python
class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=8, num_layers=6, max_len=1024):
        super().__init__()
        self.embed   = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len)
        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, d_model*4,
                                                    batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        self.norm    = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        seq_len = x.size(1)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=x.device)
        emb = self.pos_enc(self.embed(x))
        # Self-attention only (memory = emb for simplicity)
        out = self.norm(self.decoder(emb, emb, tgt_mask=causal_mask))
        return self.lm_head(out)   # (batch, seq_len, vocab_size)
```

---

## Knowledge Check

**Questions**
1. What is the computational complexity of self-attention with respect to sequence length?
2. Why must we divide QK^T by √d_k in scaled dot-product attention?
3. What does the causal mask prevent? Why is it needed for language modeling but not for classification?
4. What does `src_key_padding_mask` do in `TransformerEncoder.forward`?
5. Why does the Transformer need positional encoding while the LSTM does not?

**Problems**
1. Implement scaled dot-product attention from scratch and verify it matches `F.scaled_dot_product_attention`.
2. Train `TransformerClassifier` on the SST-2 sentiment dataset. Compare to the BiLSTM from Module 9.
3. Visualize attention weights: extract `attn_weights` from a trained `nn.MultiheadAttention` layer and plot the attention matrix as a heatmap for a sample sentence.
4. Implement a Transformer language model and train it on `tiny-shakespeare`. Generate 500 characters with temperature sampling.
