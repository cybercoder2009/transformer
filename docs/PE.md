# Positional Encoding (PE)

| Category | Core Idea | Example Models | Trade-offs |
| --- | --- | --- | --- |
| Sinusoidal | Compute fixed `sin`/`cos` vectors across frequencies and add them to token embeddings | Original Transformer | No trainable params, but adding at the input mixes semantics with position and extrapolates poorly |
| Learned | Treat each position index like a regular token, learn its vector via backprop, and add it | BERT, GPT-1/2/3 | Expressive, but hard-capped at training length (e.g. trained at 512 fails or degrades at 513) |
| Relative | Inject relative distance $(m - n)$ bias or vectors directly during Attention | Transformer-XL, T5, DeBERTa | Better linguistic prior, but slightly higher compute/memory overhead and less simple |
| ALiBi (Linear Bias) | Leave `Q`/`K` untouched; subtract a penalty proportional to distance from attention scores | BLOOM, MPT | Minimalist with strong length extrapolation, but introduces recency bias and has a smaller ecosystem than RoPE |
| RoPE (Rotary Position Embedding) | Pair adjacent dimensions and rotate `Q` and `K` in 2D planes by position-dependent angles | LLaMA, Qwen, DeepSeek, Mistral, Gemma | Dominant standard. Zero cross-noise, preserves vector norm, encodes relative distance natively, and scales to 1M+ context with YaRN/NTK/LongRoPE |

## Sinusoidal

$$
\begin{aligned}
Q &= W_q(X_m + P_m) \\
K &= W_k(X_n + P_n) \\
Score &= Q^T K = (X_m + P_m)^T W_q^T W_k (X_n + P_n) \\
      &= \underbrace{X_m^T W_q^T W_k X_n}_{\text{pure semantics}} + \underbrace{X_m^T W_q^T W_k P_n + P_m^T W_q^T W_k X_n}_{\text{cross-noise}} + \underbrace{P_m^T W_q^T W_k P_n}_{\text{pure position}}
\end{aligned}
$$

> $X$: input vector representation of a token
> $W_k, W_q$: learnable parameter matrices; each Transformer layer owns its own $W_k, W_q$ (persisted in the checkpoint file)
> Both the pure semantics term and pure position term are meaningful; the two middle cross-terms ($X_m \leftrightarrow P_n$, $P_m \leftrightarrow X_n$) entangle semantics with position, wasting model capacity to compensate.

## RoPE (Rotary Position Embedding)

$$
\begin{aligned}
Q &= R_m (W_q X_m) \\
K &= R_n (W_k X_n) \\
Score &= Q^T K = (R_m W_q X_m)^T (R_n W_k X_n) \\
      &= X_m^T W_q^T (R_m^T R_n) W_k X_n \\
      &= X_m^T W_q^T R_{n-m} W_k X_n
\end{aligned}
$$

> Clean: each vector is rotated using its absolute index ($R_m$ on $W_q X_m$, $R_n$ on $W_k X_n$), and in the dot product they cancel out to $R_m^T R_n = R_{n-m}$ — so the attention score depends only on relative distance $(n - m)$, eliminating the cross-noise terms introduced by Sinusoidal PE.
