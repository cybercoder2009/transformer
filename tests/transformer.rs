use burn::backend::NdArray;
use burn::tensor::{Int, Tensor};
use happy_llm::transformer::{Transformer, TransformerConfig};

#[test]
fn test_transformer_translation_smoke() {
    type B = NdArray;
    let device = Default::default();

    // 迷你词表: ["<bos>", "<eos>", "Thank", "you", "very", "much", "非常", "感谢", "你"]
    let vocab_size = 9;
    let config = TransformerConfig {
        vocab_size,
        d_model: 16,
        n_layers: 2,
        n_heads: 2,
        max_seq_len: 8,
        dropout: 0.1,
    };
    let model = Transformer::<B>::new(&config, &device);

    // 英文源序列: Thank you very much <eos>
    let src = Tensor::<B, 2, Int>::from_ints([[2, 3, 4, 5, 1]], &device);
    // 中文目标前缀: <bos> 非常 感谢 你
    let decoder_input_ids = Tensor::<B, 2, Int>::from_ints([[0, 6, 7, 8]], &device);
    // 中文预测标签: 非常 感谢 你 <eos>
    let targets = Tensor::<B, 2, Int>::from_ints([[6, 7, 8, 1]], &device);

    // 1. 训练模式：返回所有位置的 logits 和交叉熵 loss
    let (logits, loss) = model.forward(src.clone(), decoder_input_ids, Some(targets));
    assert_eq!(logits.dims(), [1, 4, 9]);
    assert!(loss.is_some());

    // 2. 推理模式：只给 <bos> 非常，预测下一个词
    let prefix = Tensor::<B, 2, Int>::from_ints([[0, 6]], &device);
    let (next_logits, next_loss) = model.forward(src, prefix, None);
    println!("next_logits: {}", next_logits);
    assert_eq!(next_logits.dims(), [1, 1, 9]);
    assert!(next_loss.is_none());
}
