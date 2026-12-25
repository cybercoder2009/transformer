use burn::backend::NdArray;
use burn::prelude::*;
use transformer::input::init_input_embedding;

#[test]
fn test_input_embedding() {
    type B = NdArray;
    let device = Default::default();

    let vocab_size = 1000;
    let d_model = 64;
    let embedding = init_input_embedding::<B>(vocab_size, d_model, &device);

    // 模拟 batch_size = 2, seq_len = 5 的输入 Token ID
    let input_ids = Tensor::<B, 2, Int>::from_ints(
        [[10, 25, 300, 42, 7], [1, 2, 3, 4, 5]],
        &device,
    );

    let output = embedding.forward(input_ids);
    assert_eq!(output.dims(), [2, 5, 64]);
}
