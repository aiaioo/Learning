# Module 9: Sequence Models and NLP

**Path:** NLP & Sequence Models

**Nodes taught here:** `nn.Embedding`, `nn.RNN`, `nn.LSTM`, `nn.GRU`, text tokenization, sequence batching, packing  
**Prerequisite modules:** [6. Training Loop](../6.%20Training%20Loop/README.md)

---

## 9.1 Working with Text

Neural networks work with numbers, not words. Text must be converted to numerical form:

1. **Tokenization** — split text into tokens (words, subwords, characters)
2. **Vocabulary** — map each token to an integer ID
3. **Embedding** — map each integer to a dense vector

---

## 9.2 `nn.Embedding` — Token Lookup Table

`nn.Embedding(num_embeddings, embedding_dim)` is simply a learnable matrix of shape `(vocab_size, embed_dim)`. Looking up token ID `i` returns the i-th row.

```python
import torch, torch.nn as nn

vocab_size = 10000
embed_dim  = 128

embedding = nn.Embedding(vocab_size, embed_dim)

# A batch of 4 sequences, each of length 20 (token IDs)
token_ids = torch.randint(0, vocab_size, (4, 20))
out = embedding(token_ids)
print(out.shape)   # torch.Size([4, 20, 128])
```

You can also initialize from pre-trained word vectors (GloVe, Word2Vec):

```python
pretrained = torch.randn(vocab_size, embed_dim)  # replace with real vectors
embedding  = nn.Embedding.from_pretrained(pretrained, freeze=False)
```

---

## 9.3 `nn.RNN` — Simple Recurrent Network

An RNN processes a sequence one step at a time, carrying a hidden state forward.

```python
rnn = nn.RNN(
    input_size=128,    # embedding dimension
    hidden_size=256,   # hidden state dimension
    num_layers=2,      # stacked RNN layers
    batch_first=True,  # input shape: (batch, seq, feature)
    dropout=0.3,       # dropout between layers (only with num_layers > 1)
    bidirectional=False,
)

x = torch.randn(4, 20, 128)   # (batch=4, seq_len=20, embed_dim=128)
out, h_n = rnn(x)
print(out.shape)   # (4, 20, 256)  — output at each time step
print(h_n.shape)   # (2, 4, 256)   — final hidden state (num_layers, batch, hidden)
```

**Problem:** vanilla RNNs suffer from vanishing gradients on long sequences. Use LSTM or GRU instead.

---

## 9.4 `nn.LSTM` — Long Short-Term Memory

LSTM adds a separate **cell state** that can carry information across many steps, controlled by learned gates (input, forget, output).

```python
lstm = nn.LSTM(
    input_size=128,
    hidden_size=256,
    num_layers=2,
    batch_first=True,
    dropout=0.3,
    bidirectional=True,   # process sequence in both directions
)

x       = torch.randn(4, 20, 128)
out, (h_n, c_n) = lstm(x)
print(out.shape)   # (4, 20, 512)  — 256*2 for bidirectional
print(h_n.shape)   # (4, 4, 256)   — (num_layers*num_dirs, batch, hidden)
```

---

## 9.5 `nn.GRU` — Gated Recurrent Unit

GRU is a simplified LSTM with fewer parameters (no separate cell state). Often performs similarly to LSTM.

```python
gru = nn.GRU(input_size=128, hidden_size=256, batch_first=True)
out, h_n = gru(x)
```

---

## 9.6 Text Classification with LSTM

```python
class TextClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size, num_classes, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_size, num_layers=num_layers,
                            batch_first=True, dropout=0.3, bidirectional=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        # x: (batch, seq_len) — token IDs
        emb = self.embedding(x)                  # (batch, seq_len, embed_dim)
        _, (h_n, _) = self.lstm(emb)             # h_n: (num_layers*2, batch, hidden)
        # Concatenate last forward and backward hidden states
        forward_h  = h_n[-2]                     # (batch, hidden)
        backward_h = h_n[-1]                     # (batch, hidden)
        h = torch.cat([forward_h, backward_h], dim=-1)  # (batch, hidden*2)
        return self.classifier(h)

model = TextClassifier(vocab_size=10000, embed_dim=128, hidden_size=256, num_classes=2)
x = torch.randint(0, 10000, (8, 50))   # batch of 8, sequence length 50
print(model(x).shape)   # torch.Size([8, 2])
```

---

## 9.7 Handling Variable-Length Sequences

Real text has variable-length sequences. We **pad** shorter sequences to the same length and use `pack_padded_sequence` to skip the padded positions in the LSTM.

```python
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

# Suppose lengths is a tensor of actual sequence lengths before padding
lengths = torch.tensor([50, 40, 30, 20])
x       = torch.randn(4, 50, 128)   # already padded to max_len=50

packed   = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=True)
out_pack, (h_n, c_n) = lstm(packed)
out, _   = pad_packed_sequence(out_pack, batch_first=True)
print(out.shape)   # (4, 50, 512) with zeros in padded positions
```

Alternatively, set `padding_idx=0` in `nn.Embedding` and use an attention mechanism to weight away padding.

---

## 9.8 Character-Level Language Model (Generative RNN)

A language model predicts the next token given all previous tokens. Here's a minimal character-level example:

```python
class CharLM(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_size=256):
        super().__init__()
        self.embed  = nn.Embedding(vocab_size, embed_dim)
        self.lstm   = nn.LSTM(embed_dim, hidden_size, batch_first=True)
        self.linear = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        out, hidden = self.lstm(self.embed(x), hidden)
        return self.linear(out), hidden   # logits over vocab at each step

# Training: input is x[t], target is x[t+1]
# Generation: sample from softmax(logits) and feed back as next input
```

---

## Knowledge Check

**Questions**
1. What is the shape of `nn.Embedding(5000, 64)`'s weight matrix?
2. In an LSTM, what is the difference between the hidden state `h_n` and the cell state `c_n`?
3. Why is a bidirectional LSTM useful for classification but not for language modeling?
4. What problem does `pack_padded_sequence` solve and why does it matter for performance?
5. Why does `nn.GRU` use fewer parameters than `nn.LSTM` for the same hidden size?

**Problems**
1. Build a character-level text classifier that predicts the language of a short text (English / French / Spanish). Use a dataset of Wikipedia sentences. Report accuracy.
2. Implement the character-level language model above. Train on a small text file (e.g., a novel). Generate 200 characters of text starting from a seed prompt.
3. Compare single-layer vs 2-layer LSTM on the IMDb sentiment classification task. Plot validation accuracy over epochs.
4. Implement a sequence tagger (NER-style): given a sequence of tokens, predict a label (B, I, O) for each token. Use a bidirectional LSTM + linear head.
