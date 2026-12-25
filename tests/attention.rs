use burn::backend::NdArray;
use burn::nn::LinearConfig;
use burn::tensor::{Distribution, Tensor};
use transformer::attention::{attention, MultiHeadAttention};

#[test]
fn test_attention() {
    type B = NdArray;
    let device = Default::default();

    // 模拟 batch_size = 2, seq_len = 3, d_k = 8
    let q = Tensor::<B, 3>::random([2, 3, 8], Distribution::Default, &device);
    let k = Tensor::<B, 3>::random([2, 3, 8], Distribution::Default, &device);
    let v = Tensor::<B, 3>::random([2, 3, 8], Distribution::Default, &device);

    let output = attention(q, k, v);
    assert_eq!(output.dims(), [2, 3, 8]);
}

#[test]
fn test_self_attention_with_projections() {
    type B = NdArray;
    let device = Default::default();

    let x = Tensor::<B, 3>::random([1, 3, 8], Distribution::Default, &device);

    let wq = LinearConfig::new(8, 8).with_bias(false).init::<B>(&device);
    let wk = LinearConfig::new(8, 8).with_bias(false).init::<B>(&device);
    let wv = LinearConfig::new(8, 8).with_bias(false).init::<B>(&device);

    let q = wq.forward(x.clone());
    let k = wk.forward(x.clone());
    let v = wv.forward(x);

    let output = attention(q, k, v);
    assert_eq!(output.dims(), [1, 3, 8]);
}

#[test]
fn test_multi_head_attention() {
    type B = NdArray;
    let device = Default::default();

    let mha = MultiHeadAttention::<B>::new(64, 8, 8, 128, 0.0, true, &device);
    let x = Tensor::<B, 3>::random([2, 10, 64], Distribution::Default, &device);

    let output = mha.forward(x.clone(), x.clone(), x);
    assert_eq!(output.dims(), [2, 10, 64]);
}
