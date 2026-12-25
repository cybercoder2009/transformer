use burn::module::Module;
use burn::nn::{LayerNorm, LayerNormConfig};
use burn::tensor::{backend::Backend, Tensor};

use crate::attention::multi_head::MultiHeadAttention;
use crate::config::Model;
use crate::mlp::MLP;

/// DecoderLayer：Masked Self-Attention + Cross-Attention + MLP
#[derive(Module, Debug)]
pub struct DecoderLayer<B: Backend> {
    attention_masked: MultiHeadAttention<B>,
    attention_masked_norm: LayerNorm<B>,
    attention_cross: MultiHeadAttention<B>,
    attention_cross_norm: LayerNorm<B>,
    mlp: MLP<B>,
    mlp_norm: LayerNorm<B>,
}

impl<B: Backend> DecoderLayer<B> {
    pub fn new(args: &Model, device: &B::Device) -> Self {
        let attention_masked = MultiHeadAttention::new(args, true, device);
        let attention_masked_norm = LayerNormConfig::new(args.dim_model).init(device);
        let attention_cross = MultiHeadAttention::new(args, false, device);
        let attention_cross_norm = LayerNormConfig::new(args.dim_model).init(device);
        let mlp = MLP::new(args.dim_model, args.dim_model * 4, args.dropout, device);
        let mlp_norm = LayerNormConfig::new(args.dim_model).init(device);

        Self {
            attention_masked,
            attention_masked_norm,
            attention_cross,
            attention_cross_norm,
            mlp,
            mlp_norm,
        }
    }

    pub fn forward(&self, x: Tensor<B, 3>, enc_out: Tensor<B, 3>) -> Tensor<B, 3> {
        let norm_x = self.attention_masked_norm.forward(x.clone());
        let x = x + self.attention_masked.forward(norm_x.clone(), norm_x.clone(), norm_x);

        let norm_x = self.attention_cross_norm.forward(x.clone());
        let h = x + self.attention_cross.forward(norm_x, enc_out.clone(), enc_out);

        h.clone() + self.mlp.forward(self.mlp_norm.forward(h))
    }
}

/// Decoder: stack of `n_layers` DecoderLayer blocks.
#[derive(Module, Debug)]
pub struct Decoder<B: Backend> {
    layers: Vec<DecoderLayer<B>>,
    norm: LayerNorm<B>,
}

impl<B: Backend> Decoder<B> {
    pub fn new(args: &Model, device: &B::Device) -> Self {
        let layers = (0..args.n_layers_decoder)
            .map(|_| DecoderLayer::new(args, device))
            .collect();
        let norm = LayerNormConfig::new(args.dim_model).init(device);
        Self { layers, norm }
    }

    pub fn forward(&self, mut x: Tensor<B, 3>, enc_out: Tensor<B, 3>) -> Tensor<B, 3> {
        for layer in &self.layers {
            x = layer.forward(x, enc_out.clone());
        }
        self.norm.forward(x)
    }
}
