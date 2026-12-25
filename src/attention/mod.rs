pub mod causal;
pub mod multi_head;

use burn::tensor::{backend::Backend, Tensor};

/// Repeats K/V heads from `n_kv_heads` to `n_kv_heads * n_rep` for GQA/MQA alignment with Q heads.
/// x: [bs, slen, n_kv_heads, dim_head]
pub(crate) fn repeat_kv<B: Backend>(x: Tensor<B, 4>, n_rep: usize) -> Tensor<B, 4> {
    if n_rep == 1 {
        return x;
    }

    let [bs, slen, n_kv_heads, dim_head] = x.dims();
    x.unsqueeze_dim::<5>(3)
        .repeat_dim(3, n_rep)
        .reshape([bs, slen, n_kv_heads * n_rep, dim_head])
}
