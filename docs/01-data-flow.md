# 01 Data Flow & Memory State

## 1.1 End-to-End Data Flow

```text
raw text
  ↓  tokenizers::Tokenizer::encode()            [CPU / preprocessing]
ids: [bs, len_seq] (Int)
  ↓  Embedding (table lookup)                   [trainable weights]
X: [bs, len_seq, dim_model]
  ↓  repeat N layers (DecoderOnlyLayer)
     ├─ RmsNorm(X) → RoPE + GQA Attention → residual h = X + attn_out
     └─ RmsNorm(h) → SwiGLUMLP            → residual X' = h + mlp_out
X_final: [bs, len_seq, dim_model]
  ↓  RmsNorm                                    [trainable weights]
  ↓  Linear (LM Head)                           [trainable weights]
logits: [bs, len_seq | 1, n_vocab]
  ↓  CrossEntropyLoss (train) / Top-K sampling (infer)
next_id
  ↓  tokenizers::Tokenizer::decode(next_id)     [CPU / postprocessing]
output text
```

Core operator formulas (repeated `N` layers):
- **Attention**: $\text{softmax}\!\left(\dfrac{QK^T}{\sqrt{\text{dim\_head}}} + \text{Mask}\right)V$
- **SwiGLU MLP**: $W_2\!\left(\text{SiLU}(W_1(z)) \odot W_3(z)\right)$

## 1.2 Naming Conventions (all `usize`)

Prefix-first naming keeps autocomplete and mental models consistent:
- **`dim_*` (vector width)**: `dim_model`, `dim_head` (`dim_model / n_heads`), `dim_hidden`
- **`n_*` (counts)**: `n_batch` (abbreviated `bs`), `n_heads`, `n_kv_heads`, `n_layers_encoder`, `n_layers_decoder`, `n_vocab`
- **`len_*` (sequence length)**: `len_seq`, `len_max_seq`

In Rust / Burn, all tensor shapes and indices use `usize`; values are only cast to `f64` temporarily for floating-point math such as `/(dim_head as f64).sqrt()`.

## 1.3 Memory & State Table

| Module | State Held in Memory | `forward(&self)` | Updated When |
| --- | --- | --- | --- |
| `Embedding` | Token table `[n_vocab, dim_model]` | Read-only lookup | `backward()` + `optim.step()` |
| `RmsNorm` | Scale vector `gamma [dim_model]` | Read-only | `backward()` + `optim.step()` |
| `RoPE` (`cos`, `sin`) | Precomputed table `[len_max_seq, dim_head/2]` | Read-only buffer | **Never** |
| `CausalAttention` | `wq/wk/wv/wo` + upper-triangular `mask` | Read-only (no KV cache) | `backward()` + `optim.step()` |
| `SwiGLUMLP` | `w1/w2/w3` (with `SiLU` activation) | Read-only | `backward()` + `optim.step()` |
| `LM Head` (`output`) | `Linear [dim_model, n_vocab]` | Read-only | `backward()` + `optim.step()` |

- **Weight freezing** (e.g. LoRA): a code-level flag (`require_grad(false)` or `.detach()`). Frozen weights still run during `forward`, are skipped by `backward()`, and hold no optimizer state.
- **Inference**: all weights are strictly read-only. The only mutable runtime state appears when adding a **KV Cache** optimization.
