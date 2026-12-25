use burn::module::Module;
use burn::nn::{Dropout, DropoutConfig, Linear, LinearConfig};
use burn::tensor::activation::softmax;
use burn::tensor::{backend::Backend, Tensor};

use crate::config::Model;

use super::repeat_kv;

/// Multi-head attention supporting MHA, GQA, and MQA (with `n_rep = n_heads / n_kv_heads`):
/// - **MHA** (`n_kv_heads == n_heads`, `n_rep = 1`): equal Q/K/V heads (original Transformer, BERT, GPT-2/3, LLaMA2-7B/13B)
/// - **GQA** (`1 < n_kv_heads < n_heads`): multiple Q heads share K/V groups (LLaMA2-70B, LLaMA3, Qwen2.5, Mistral)
/// - **MQA** (`n_kv_heads == 1`): all Q heads share 1 K/V group (PaLM, Falcon-7B, StarCoder, Gemma-2B)
#[derive(Module, Debug)]
pub struct MultiHeadAttention<B: Backend> {
    wq: Linear<B>,
    wk: Linear<B>,
    wv: Linear<B>,
    wo: Linear<B>,
    attn_dropout: Dropout,
    resid_dropout: Dropout,
    n_heads: usize,
    n_kv_heads: usize,
    dim_head: usize,
    mask: Option<Tensor<B, 4>>,
    is_causal: bool,
}

impl<B: Backend> MultiHeadAttention<B> {
    pub fn new(args: &Model, is_causal: bool, device: &B::Device) -> Self {
        assert!(args.dim_model % args.n_heads == 0, "dim_model % n_heads == 0 required");
        assert!(args.n_heads % args.n_kv_heads == 0, "n_heads % n_kv_heads == 0 required");
        let dim_head = args.dim_model / args.n_heads;

        let wq = LinearConfig::new(args.dim_model, args.n_heads * dim_head)
            .with_bias(false)
            .init(device);
        let wk = LinearConfig::new(args.dim_model, args.n_kv_heads * dim_head)
            .with_bias(false)
            .init(device);
        let wv = LinearConfig::new(args.dim_model, args.n_kv_heads * dim_head)
            .with_bias(false)
            .init(device);
        let wo = LinearConfig::new(args.n_heads * dim_head, args.dim_model)
            .with_bias(false)
            .init(device);

        let attn_dropout = DropoutConfig::new(args.dropout).init();
        let resid_dropout = DropoutConfig::new(args.dropout).init();

        let mask = if is_causal {
            let m = Tensor::<B, 4>::full(
                [1, 1, args.len_max_seq, args.len_max_seq],
                f32::NEG_INFINITY,
                device,
            )
            .triu(1);
            Some(m)
        } else {
            None
        };

        Self {
            wq,
            wk,
            wv,
            wo,
            attn_dropout,
            resid_dropout,
            n_heads: args.n_heads,
            n_kv_heads: args.n_kv_heads,
            dim_head,
            is_causal,
            mask,
        }
    }

    pub fn forward(&self, q: Tensor<B, 3>, k: Tensor<B, 3>, v: Tensor<B, 3>) -> Tensor<B, 3> {
        let [bsz, q_len, _] = q.dims();
        let [k_bsz, kv_len, _] = k.dims();
        let [v_bsz, v_len, _] = v.dims();
        assert!(
            k_bsz == bsz && v_bsz == bsz && v_len == kv_len,
            "Q, K, V must share the same batch size, and K and V must share the same sequence length"
        );

        let xq = self.wq.forward(q);
        let xk = self.wk.forward(k);
        let xv = self.wv.forward(v);

        let n_rep = self.n_heads / self.n_kv_heads;
        let xq = xq
            .reshape([bsz, q_len, self.n_heads, self.dim_head])
            .swap_dims(1, 2);
        let xk = repeat_kv(
            xk.reshape([bsz, kv_len, self.n_kv_heads, self.dim_head]),
            n_rep,
        )
        .swap_dims(1, 2);
        let xv = repeat_kv(
            xv.reshape([bsz, kv_len, self.n_kv_heads, self.dim_head]),
            n_rep,
        )
        .swap_dims(1, 2);

        let mut scores = xq.matmul(xk.transpose()) / (self.dim_head as f64).sqrt();

        if self.is_causal {
            if let Some(mask) = &self.mask {
                scores = scores + mask.clone().slice([0..1, 0..1, 0..q_len, 0..kv_len]);
            }
        }

        let weights = self.attn_dropout.forward(softmax(scores, 3));
        let output = weights.matmul(xv);

        let output = output
            .swap_dims(1, 2)
            .reshape([bsz, q_len, self.n_heads * self.dim_head]);

        self.resid_dropout.forward(self.wo.forward(output))
    }
}
