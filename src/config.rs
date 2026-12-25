use serde::Deserialize;

/// Top-level configuration matching `[model]`, `[train]`, `[infer]` sections.
#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub model: Model,
    pub train: Train,
    pub infer: Infer,
}

/// Model architecture hyperparameters.
#[derive(Debug, Clone, Deserialize)]
pub struct Model {
    pub dim_model: usize,
    pub n_layers_encoder: usize,
    pub n_layers_decoder: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub n_vocab: usize,
    pub dim_hidden: Option<usize>,
    pub multiple_of: usize,
    pub norm_eps: f64,
    pub len_max_seq: usize,
    pub dropout: f64,
    pub flash_attn: bool,
}

/// Training hyperparameters.
#[derive(Debug, Clone, Deserialize)]
pub struct Train {
    /// Micro-batch size (samples per forward/backward pass on device).
    pub n_batch: usize,
    /// Gradient accumulation steps before each optimizer update.
    pub grad_accum_steps: usize,
    /// Learning rate step size.
    pub learning_rate: f64,
    /// how many runs for all pre-train data
    pub epochs: usize,
    pub checkpoint_dir: String,
    pub tokenizer_path: String,
    pub data_path: String,
}

/// Inference hyperparameters.
#[derive(Debug, Clone, Deserialize)]
pub struct Infer {
    pub checkpoint_path: String,
    pub tokenizer_path: String,
    pub temperature: f64,
    pub top_k: usize,
    pub max_new_tokens: usize,
}
