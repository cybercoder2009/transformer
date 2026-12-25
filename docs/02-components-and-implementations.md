# 02 Core Components: Theory & Rust Implementations

This chapter breaks down each building block, distinguishing **Burn built-in modules** from **hand-written Rust code**.

## 2.1 Embedding & RMSNorm (Burn Built-in)

- **Embedding**: maps integer token IDs to `dim_model`-dimensional vectors via row lookup.
- **RMSNorm**: normalizes each token vector by its root mean square to stabilize deep networks (omits mean subtraction compared to `LayerNorm`).

```rust
use burn::nn::{EmbeddingConfig, RmsNormConfig};

let tok_embeddings = EmbeddingConfig::new(args.n_vocab, args.dim_model).init(device);
let norm = RmsNormConfig::new(args.dim_model)
    .with_epsilon(args.norm_eps)
    .init(device);
```

## 2.2 RoPE — Rotary Position Embedding (`src/pe/rope.rs`)

- **Motivation**: matrix multiplication has no built-in sense of row order. RoPE pairs adjacent dimensions in `Q` and `K` and rotates each pair by an angle proportional to its token position, making `Q · K^T` depend naturally on **relative distance**.
- **Implementation**:
  - `precompute_freqs_cis`: precomputes `[len_max_seq, dim_head / 2]` `cos`/`sin` tables once at init (read-only buffer).
  - `apply_rotary_emb`: rotates `Q` and `K` pairs during the forward pass.

## 2.3 Attention & MHA / GQA / MQA (`src/attention/`)

- Shared helper `repeat_kv` lives in `src/attention/mod.rs` (no `pub use` re-exports; callers always use explicit full paths).
- `src/attention/multi_head.rs`: general `MultiHeadAttention` supporting self/cross attention with configurable `is_causal: bool`.
- `src/attention/causal.rs`: `CausalAttention` for modern Decoder-only LLMs (always self-attention, always causal, built-in RoPE).

Core formula:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}} + \text{Mask}\right)V
$$

- `wq/wk/wv` project inputs into heads; `wo` fuses concatenated head outputs back into the residual stream.
- **Causal mask**: `Tensor::full([1, 1, len_max_seq, len_max_seq], f32::NEG_INFINITY, device).triu(1)`.
- **MHA / GQA / MQA unified** via `n_rep = n_heads / n_kv_heads` computed at runtime:

| Mode | Relation | Trade-off | Example Models |
| --- | --- | --- | --- |
| MHA | `n_kv_heads == n_heads` | Highest capacity, largest KV cache | BERT, GPT-2/3, LLaMA2-7B/13B |
| GQA | `1 < n_kv_heads < n_heads` | Balanced quality & memory | LLaMA2-70B, LLaMA3, Qwen2.5, MiniMind |
| MQA | `n_kv_heads == 1` | Smallest KV cache | PaLM, Falcon-7B, Gemma-2B |

## 2.4 SwiGLU MLP (`src/mlp.rs`)

- **Role split**: Attention mixes information **across tokens**; MLP transforms each token **independently** (non-linear activation `SiLU` lives here).
- **Structure**: `w1` (gate branch, `dim_model → dim_hidden`), `w3` (value branch, `dim_model → dim_hidden`), `w2` (down-projection, `dim_hidden → dim_model`).

```rust
pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
    let gate = silu(self.w1.forward(x.clone())) * self.w3.forward(x);
    self.dropout.forward(self.w2.forward(gate))
}
```
