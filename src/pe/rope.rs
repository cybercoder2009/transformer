use burn::tensor::{backend::Backend, Int, Tensor};

/// Precomputes RoPE frequency tables (cos, sin), each with shape `[len_seq, dim_head / 2]`.
pub fn precompute_freqs_cis<B: Backend>(
    dim_head: usize,
    len_seq: usize,
    theta: f32,
    device: &B::Device,
) -> (Tensor<B, 2>, Tensor<B, 2>) {
    assert!(dim_head % 2 == 0, "dim_head must be even");
    let half = dim_head / 2;
    let freqs: Vec<f32> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / dim_head as f32))
        .collect();
    let freqs = Tensor::<B, 1>::from_floats(freqs.as_slice(), device).unsqueeze_dim::<2>(0); // [1, half]
    let t = Tensor::<B, 1, Int>::arange(0..len_seq as i64, device)
        .float()
        .unsqueeze_dim::<2>(1); // [len_seq, 1]
    let angles = t.matmul(freqs); // [len_seq, half]
    (angles.clone().cos(), angles.sin())
}

/// Applies Rotary Position Embedding (RoPE) to Q and K.
/// xq/xk: [bs, len_seq, n_heads, dim_head], cos/sin: [len_seq, dim_head / 2]
pub fn apply_rotary_emb<B: Backend>(
    xq: Tensor<B, 4>,
    xk: Tensor<B, 4>,
    cos: Tensor<B, 2>,
    sin: Tensor<B, 2>,
) -> (Tensor<B, 4>, Tensor<B, 4>) {
    let apply_one = |x: Tensor<B, 4>, c: Tensor<B, 4>, s: Tensor<B, 4>| {
        let [bs, slen, n_heads, dim_head] = x.dims();
        let half = dim_head / 2;
        let x_pair = x.reshape([bs, slen, n_heads, half, 2]);
        let x_r = x_pair
            .clone()
            .slice([0..bs, 0..slen, 0..n_heads, 0..half, 0..1])
            .squeeze_dim::<4>(4);
        let x_i = x_pair
            .slice([0..bs, 0..slen, 0..n_heads, 0..half, 1..2])
            .squeeze_dim::<4>(4);
        let out_r = x_r.clone() * c.clone() - x_i.clone() * s.clone();
        let out_i = x_r * s + x_i * c;
        Tensor::stack::<5>(vec![out_r, out_i], 4).reshape([bs, slen, n_heads, dim_head])
    };

    let [_, slen, _, dim_head] = xq.dims();
    let half = dim_head / 2;
    let c = cos.reshape([1, slen, 1, half]);
    let s = sin.reshape([1, slen, 1, half]);
    (apply_one(xq, c.clone(), s.clone()), apply_one(xk, c, s))
}
