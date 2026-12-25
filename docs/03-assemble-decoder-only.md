# 03 Assembling the Decoder-Only Backbone

Source: [src/models/decoder_only.rs](../src/models/decoder_only.rs).

## 3.1 `DecoderOnlyLayer` (Pre-Norm)

Modern LLMs (LLaMA2 / MiniMind / Qwen) use **Pre-Norm**: normalize *before* Attention and MLP, then add back to the residual stream.

```rust
pub fn forward(
    &self,
    x: Tensor<B, 3>,
    freqs_cos: Tensor<B, 2>,
    freqs_sin: Tensor<B, 2>,
) -> Tensor<B, 3> {
    let h = x.clone()
        + self
            .attention
            .forward(self.attention_norm.forward(x), freqs_cos, freqs_sin);
    h.clone() + self.feed_forward.forward(self.ffn_norm.forward(h))
}
```

> `Attention` + `MLP` together form **1 `DecoderOnlyLayer`**, stacked `N` times (`Vec<DecoderOnlyLayer<B>>`), each with its own independent weight matrices.

## 3.2 `DecoderOnlyModel` & `full_logits` Optimization

```rust
pub fn forward(&self, tokens: Tensor<B, 2, Int>, full_logits: bool) -> Tensor<B, 3> {
    let [bsz, seqlen] = tokens.dims();
    let mut h = self.dropout.forward(self.tok_embeddings.forward(tokens));

    let cos = self.freqs_cos.clone().slice([0..seqlen]);
    let sin = self.freqs_sin.clone().slice([0..seqlen]);

    for layer in &self.layers {
        h = layer.forward(h, cos.clone(), sin.clone());
    }
    h = self.norm.forward(h);

    if full_logits {
        // Training: project all timesteps [bsz, seqlen, n_vocab]
        self.output.forward(h)
    } else {
        // Inference: project only the last timestep [bsz, 1, n_vocab]
        let last = h.slice([0..bsz, (seqlen - 1)..seqlen]);
        self.output.forward(last)
    }
}
```
