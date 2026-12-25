use burn::module::Module;
use burn::nn::{
    Dropout, DropoutConfig, Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm,
    RmsNormConfig,
};
use burn::tensor::{backend::Backend, Int, Tensor};

use crate::attention::causal::CausalAttention;
use crate::config::Model;
use crate::mlp::SwiGLUMLP;
use crate::pe::rope::precompute_freqs_cis;

#[derive(Module, Debug)]
pub struct DecoderOnlyLayer<B: Backend> {
    attention: CausalAttention<B>,
    feed_forward: SwiGLUMLP<B>,
    attention_norm: RmsNorm<B>,
    ffn_norm: RmsNorm<B>,
}

impl<B: Backend> DecoderOnlyLayer<B> {
    pub fn new(args: &Model, device: &B::Device) -> Self {
        let attention = CausalAttention::new(args, device);
        let feed_forward = SwiGLUMLP::new(
            args.dim_model,
            args.dim_hidden,
            args.multiple_of,
            args.dropout,
            device,
        );
        let attention_norm = RmsNormConfig::new(args.dim_model)
            .with_epsilon(args.norm_eps)
            .init(device);
        let ffn_norm = RmsNormConfig::new(args.dim_model)
            .with_epsilon(args.norm_eps)
            .init(device);

        Self {
            attention,
            feed_forward,
            attention_norm,
            ffn_norm,
        }
    }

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
}

#[derive(Module, Debug)]
pub struct DecoderOnlyModel<B: Backend> {
    tok_embeddings: Embedding<B>,
    dropout: Dropout,
    layers: Vec<DecoderOnlyLayer<B>>,
    norm: RmsNorm<B>,
    output: Linear<B>,
    freqs_cos: Tensor<B, 2>,
    freqs_sin: Tensor<B, 2>,
    pub len_max_seq: usize,
    pub n_vocab: usize,
}

impl<B: Backend> DecoderOnlyModel<B> {
    pub fn new(args: &Model, device: &B::Device) -> Self {
        let tok_embeddings = EmbeddingConfig::new(args.n_vocab, args.dim_model).init(device);
        let dropout = DropoutConfig::new(args.dropout).init();
        let layers = (0..args.n_layers_decoder)
            .map(|_| DecoderOnlyLayer::new(args, device))
            .collect();
        let norm = RmsNormConfig::new(args.dim_model)
            .with_epsilon(args.norm_eps)
            .init(device);
        let output = LinearConfig::new(args.dim_model, args.n_vocab)
            .with_bias(false)
            .init(device);

        let (freqs_cos, freqs_sin) = precompute_freqs_cis::<B>(
            args.dim_model / args.n_heads,
            args.len_max_seq,
            10000.0,
            device,
        );

        Self {
            tok_embeddings,
            dropout,
            layers,
            norm,
            output,
            freqs_cos,
            freqs_sin,
            len_max_seq: args.len_max_seq,
            n_vocab: args.n_vocab,
        }
    }

    /// tokens: [bsz, seqlen]
    /// Training: `full_logits = true` returns `[bsz, seqlen, n_vocab]`.
    /// Inference: `full_logits = false` projects only the last timestep, returning `[bsz, 1, n_vocab]`.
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
            self.output.forward(h)
        } else {
            let last = h.slice([0..bsz, (seqlen - 1)..seqlen]);
            self.output.forward(last)
        }
    }
}
