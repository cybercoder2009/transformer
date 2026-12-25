use burn::module::Module;
use burn::nn::{Dropout, DropoutConfig, Linear, LinearConfig};
use burn::tensor::activation::softmax;
use burn::tensor::{backend::Backend, Tensor};

use crate::config::Model;
use crate::pe::rope::apply_rotary_emb;

use super::repeat_kv;

/// Causal multi-head self-attention (upper-triangular mask + built-in RoPE, supports MHA / GQA / MQA).
#[derive(Module, Debug)]
pub struct CausalAttention<B: Backend> {
    wq: Linear<B>,
    wk: Linear<B>,
    wv: Linear<B>,
    wo: Linear<B>,
    attn_dropout: Dropout,
    resid_dropout: Dropout,
    n_heads: usize,
    n_kv_heads: usize,
    dim_head: usize,
    mask: Tensor<B, 4>,
}

impl<B: Backend> CausalAttention<B> {
    pub fn new(args: &Model, device: &B::Device) -> Self {
        let n_kv_heads = args.n_kv_heads;
        assert!(args.n_heads % n_kv_heads == 0, "n_heads % n_kv_heads == 0 required");
        let dim_head = args.dim_model / args.n_heads;

        let wq = LinearConfig::new(args.dim_model, args.n_heads * dim_head)
            .with_bias(false)
            .init(device);
        let wk = LinearConfig::new(args.dim_model, n_kv_heads * dim_head)
            .with_bias(false)
            .init(device);
        let wv = LinearConfig::new(args.dim_model, n_kv_heads * dim_head)
            .with_bias(false)
            .init(device);
        let wo = LinearConfig::new(args.n_heads * dim_head, args.dim_model)
            .with_bias(false)
            .init(device);

        let attn_dropout = DropoutConfig::new(args.dropout).init();
        let resid_dropout = DropoutConfig::new(args.dropout).init();

        let mask = Tensor::<B, 4>::full(
            [1, 1, args.len_max_seq, args.len_max_seq],
            f32::NEG_INFINITY,
            device,
        )
        .triu(1);

        Self {
            wq,
            wk,
            wv,
            wo,
            attn_dropout,
            resid_dropout,
            n_heads: args.n_heads,
            n_kv_heads,
            dim_head,
            mask,
        }
    }

    pub fn forward(
        &self,
        x: Tensor<B, 3>,
        freqs_cos: Tensor<B, 2>,
        freqs_sin: Tensor<B, 2>,
    ) -> Tensor<B, 3> {
        let [bsz, seqlen, _] = x.dims();

        let xq = self
            .wq
            .forward(x.clone())
            .reshape([bsz, seqlen, self.n_heads, self.dim_head]);
        let xk = self
            .wk
            .forward(x.clone())
            .reshape([bsz, seqlen, self.n_kv_heads, self.dim_head]);
        let xv = self
            .wv
            .forward(x)
            .reshape([bsz, seqlen, self.n_kv_heads, self.dim_head]);

        let (xq, xk) = apply_rotary_emb(xq, xk, freqs_cos, freqs_sin);

        let n_rep = self.n_heads / self.n_kv_heads;
        let xq = xq.swap_dims(1, 2);
        let xk = repeat_kv(xk, n_rep).swap_dims(1, 2);
        let xv = repeat_kv(xv, n_rep).swap_dims(1, 2);

        let mut scores = xq.matmul(xk.transpose()) / (self.dim_head as f64).sqrt();
        scores = scores + self.mask.clone().slice([0..1, 0..1, 0..seqlen, 0..seqlen]);
        let weights = self.attn_dropout.forward(softmax(scores, 3));
        let output = weights.matmul(xv);

        let output = output
            .swap_dims(1, 2)
            .reshape([bsz, seqlen, self.n_heads * self.dim_head]);

        self.resid_dropout.forward(self.wo.forward(output))
    }
}
