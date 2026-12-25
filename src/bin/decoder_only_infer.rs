use std::env;
use std::fs;

// use burn::backend::Wgpu;
use burn::module::Module;
use burn::record::CompactRecorder;
use burn::tensor::{Int, Tensor, TensorData};
use serde::Deserialize;
use tokenizers::Tokenizer;
use transformer::config::{Infer, Model};
use transformer::models::decoder_only::DecoderOnlyModel;

fn load_toml<T: for<'de> Deserialize<'de>>(path: &str) -> T {
    let content = fs::read_to_string(path).unwrap_or_else(|e| panic!("failed to read {path}: {e}"));
    toml::from_str(&content).unwrap_or_else(|e| panic!("failed to parse {path}: {e}"))
}

/// Top-k + temperature sampling using a lightweight LCG PRNG (no extra `rand` crate).
fn sample_next_token(logits: &[f32], temperature: f64, top_k: usize, rng_state: &mut u64) -> u32 {
    if temperature <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
    }

    let inv_temp = 1.0 / (temperature as f32);
    let mut indexed: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v * inv_temp))
        .collect();

    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
    let k = top_k.max(1).min(indexed.len());
    indexed.truncate(k);

    let max_logit = indexed[0].1;
    let mut probs: Vec<(usize, f32)> = indexed
        .into_iter()
        .map(|(i, v)| (i, (v - max_logit).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|(_, p)| p).sum();
    for (_, p) in &mut probs {
        *p /= sum;
    }

    // LCG pseudo-random in [0, 1)
    *rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let r = ((*rng_state >> 33) as f32) / ((1u64 << 31) as f32);

    let mut acc = 0.0f32;
    for (i, p) in &probs {
        acc += *p;
        if r <= acc {
            return *i as u32;
        }
    }
    probs[0].0 as u32
}

fn main() {
    // type InferBackend = burn::backend::Cuda;
    type InferBackend = burn::backend::Wgpu;
    let device = Default::default();

    let config_dir = env::args()
        .nth(1)
        .expect("usage: cargo run --release --bin decoder_only_infer -- configs/minimind \"hello\"");
    let model_cfg: Model = load_toml(&format!("{config_dir}/model.toml"));
    let infer_cfg: Infer = load_toml(&format!("{config_dir}/infer.toml"));

    let tokenizer = Tokenizer::from_file(&infer_cfg.tokenizer_path)
        .unwrap_or_else(|e| panic!("failed to load tokenizer {}: {e}", infer_cfg.tokenizer_path));

    let model = DecoderOnlyModel::<InferBackend>::new(&model_cfg, &device)
        .load_file(&infer_cfg.checkpoint_path, &CompactRecorder::new(), &device)
        .unwrap_or_else(|e| panic!("failed to load checkpoint {}: {e}", infer_cfg.checkpoint_path));

    let prompt = env::args()
        .nth(2)
        .unwrap_or_else(|| "Hows weather today?".to_string());
    let enc = tokenizer
        .encode(prompt.as_str(), false)
        .expect("failed to encode prompt");
    let mut ids: Vec<u32> = enc.get_ids().to_vec();
    let prompt_len = ids.len();

    let mut rng_state = 42u64;
    for _ in 0..infer_cfg.max_new_tokens {
        let start = ids.len().saturating_sub(model.len_max_seq);
        let ctx: Vec<i64> = ids[start..].iter().map(|&id| id as i64).collect();
        let len_seq = ctx.len();

        let x = Tensor::<InferBackend, 2, Int>::from_data(
            TensorData::new(ctx, [1, len_seq]),
            &device,
        );
        // Inference mode: project only the last timestep, returning [1, 1, n_vocab].
        let logits = model.forward(x, false);
        let logits_vec: Vec<f32> = logits.into_data().to_vec().expect("failed to read logits");

        let next_id = sample_next_token(
            &logits_vec,
            infer_cfg.temperature,
            infer_cfg.top_k,
            &mut rng_state,
        );
        ids.push(next_id);
    }

    let generated = tokenizer
        .decode(&ids[prompt_len..], true)
        .expect("failed to decode tokens");
    println!("Prompt: {prompt}");
    println!("Output: {generated}");
}
