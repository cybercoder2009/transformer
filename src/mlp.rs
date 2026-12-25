use burn::module::Module;
use burn::nn::{Dropout, DropoutConfig, Linear, LinearConfig};
use burn::tensor::activation::{relu, silu};
use burn::tensor::{backend::Backend, Tensor};

/// Feed-forward network (FFN / MLP).
#[derive(Module, Debug)]
pub struct MLP<B: Backend> {
    w1: Linear<B>,
    w2: Linear<B>,
    dropout: Dropout,
}

impl<B: Backend> MLP<B> {
    pub fn new(dim: usize, dim_hidden: usize, dropout: f64, device: &B::Device) -> Self {
        let w1 = LinearConfig::new(dim, dim_hidden)
            .with_bias(false)
            .init(device);
        let w2 = LinearConfig::new(dim_hidden, dim)
            .with_bias(false)
            .init(device);
        let dropout = DropoutConfig::new(dropout).init();
        Self { w1, w2, dropout }
    }

    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        self.dropout.forward(self.w2.forward(relu(self.w1.forward(x))))
    }
}

/// SwiGLU feed-forward network used in LLaMA2 / MiniMind.
#[derive(Module, Debug)]
pub struct SwiGLUMLP<B: Backend> {
    w1: Linear<B>,
    w2: Linear<B>,
    w3: Linear<B>,
    dropout: Dropout,
}

impl<B: Backend> SwiGLUMLP<B> {
    pub fn new(
        dim: usize,
        dim_hidden: Option<usize>,
        multiple_of: usize,
        dropout: f64,
        device: &B::Device,
    ) -> Self {
        let dim_hidden = dim_hidden.unwrap_or_else(|| {
            let h = 2 * (4 * dim) / 3;
            multiple_of * ((h + multiple_of - 1) / multiple_of)
        });
        let w1 = LinearConfig::new(dim, dim_hidden)
            .with_bias(false)
            .init(device);
        let w2 = LinearConfig::new(dim_hidden, dim)
            .with_bias(false)
            .init(device);
        let w3 = LinearConfig::new(dim, dim_hidden)
            .with_bias(false)
            .init(device);
        let dropout = DropoutConfig::new(dropout).init();
        Self { w1, w2, w3, dropout }
    }

    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let gate = silu(self.w1.forward(x.clone())) * self.w3.forward(x);
        self.dropout.forward(self.w2.forward(gate))
    }
}
