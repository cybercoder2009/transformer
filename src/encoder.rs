use burn::module::Module;
use burn::nn::{LayerNorm, LayerNormConfig};
use burn::tensor::{backend::Backend, Tensor};

use crate::attention::multi_head::MultiHeadAttention;
use crate::config::Model;
use crate::mlp::MLP;

/// EncoderLayer: Self-Attention + LayerNorm + MLP + residual connections.
#[derive(Module, Debug)]
pub struct EncoderLayer<B: Backend> {
    attention: MultiHeadAttention<B>,
    attention_norm: LayerNorm<B>,
    mlp: MLP<B>,
    mlp_norm: LayerNorm<B>,
}

impl<B: Backend> EncoderLayer<B> {
    pub fn new(args: &Model, device: &B::Device) -> Self {
        let attention = MultiHeadAttention::new(args, false, device);
        let attention_norm = LayerNormConfig::new(args.dim_model).init(device);
        let mlp = MLP::new(args.dim_model, args.dim_model * 4, args.dropout, device);
        let mlp_norm = LayerNormConfig::new(args.dim_model).init(device);

        Self {
            attention,
            attention_norm,
            mlp,
            mlp_norm,
        }
    }

    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let norm_x = self.attention_norm.forward(x.clone());
        let h = x + self.attention.forward(norm_x.clone(), norm_x.clone(), norm_x);
        h.clone() + self.mlp.forward(self.mlp_norm.forward(h))
    }
}

/// Encoder: stack of `n_layers` EncoderLayer blocks.
#[derive(Module, Debug)]
pub struct Encoder<B: Backend> {
    layers: Vec<EncoderLayer<B>>,
    norm: LayerNorm<B>,
}

impl<B: Backend> Encoder<B> {
    pub fn new(args: &Model, device: &B::Device) -> Self {
        let layers = (0..args.n_layers_encoder)
            .map(|_| EncoderLayer::new(args, device))
            .collect();
        let norm = LayerNormConfig::new(args.dim_model).init(device);
        Self { layers, norm }
    }

    pub fn forward(&self, mut x: Tensor<B, 3>) -> Tensor<B, 3> {
        for layer in &self.layers {
            x = layer.forward(x);
        }
        self.norm.forward(x)
    }
}
