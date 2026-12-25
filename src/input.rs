use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig};
use burn::tensor::{backend::Backend, Tensor, TensorData};

/// Builds the input embedding layer using Burn's built-in `EmbeddingConfig`.
pub fn init_input_embedding<B: Backend>(
    n_vocab: usize,
    dim_model: usize,
    device: &B::Device,
) -> Embedding<B> {
    EmbeddingConfig::new(n_vocab, dim_model).init(device)
}

/// Sinusoidal positional encoding module.
#[derive(Module, Debug)]
pub struct PositionalEncoding<B: Backend> {
    pe: Tensor<B, 3>,
}

impl<B: Backend> PositionalEncoding<B> {
    pub fn new(block_size: usize, n_embd: usize, device: &B::Device) -> Self {
        let mut data = vec![0.0_f32; block_size * n_embd];
        for pos in 0..block_size {
            for i in (0..n_embd).step_by(2) {
                let div_term = (-(10000.0_f64.ln()) * (i as f64) / (n_embd as f64)).exp();
                let angle = (pos as f64) * div_term;
                data[pos * n_embd + i] = angle.sin() as f32;
                if i + 1 < n_embd {
                    data[pos * n_embd + i + 1] = angle.cos() as f32;
                }
            }
        }
        let pe = Tensor::from_data(TensorData::new(data, [1, block_size, n_embd]), device);
        Self { pe }
    }

    /// x: [n_batch, len_seq, n_embd]
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [_, len_seq, _] = x.dims();
        x + self.pe.clone().slice([0..1, 0..len_seq])
    }
}
