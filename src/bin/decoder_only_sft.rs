use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

use burn::backend::{Autodiff, Cuda};
use burn::module::Module;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
use burn::record::CompactRecorder;
use burn::tensor::{Int, Tensor, TensorData};
use serde::Deserialize;
use tokenizers::Tokenizer;
use transformer::config::{Model, Train};
use transformer::models::decoder_only::DecoderOnlyModel;

#[derive(Deserialize)]
struct SftConfig {
    #[serde(flatten)]
    train: Train,
    base_checkpoint: String,
}

#[derive(Deserialize)]
struct Turn {
    #[serde(alias = "role")]
    from: String,
    #[serde(alias = "content")]
    value: String,
}

#[derive(Deserialize)]
struct ConversationLine {
    conversations: Vec<Turn>,
}

fn load_toml<T: for<'de> Deserialize<'de>>(path: &str) -> T {
    let content = fs::read_to_string(path).unwrap_or_else(|e| panic!("failed to read {path}: {e}"));
    toml::from_str(&content).unwrap_or_else(|e| panic!("failed to parse {path}: {e}"))
}

const PAD_ID: i64 = 0;

/// Encodes a conversation JSONL line into fixed-length (inputs, labels); computes loss only on assistant responses.
fn encode_conversation(
    parsed: &ConversationLine,
    tokenizer: &Tokenizer,
    len_seq: usize,
) -> Option<(Vec<i64>, Vec<i64>)> {
    if parsed.conversations.is_empty() {
        return None;
    }

    let mut tokens: Vec<i64> = Vec::new();
    let mut is_assistant: Vec<bool> = Vec::new();

    for turn in &parsed.conversations {
        let (prefix, train_loss) = match turn.from.as_str() {
            "human" | "user" => ("user: ", false),
            "assistant" => ("assistant: ", true),
            _ => continue,
        };
        let prefix_ids = tokenizer.encode(prefix, false).ok()?.get_ids().to_vec();
        let content_text = format!("{}\n", turn.value);
        let content_ids = tokenizer
            .encode(content_text.as_str(), false)
            .ok()?
            .get_ids()
            .to_vec();

        // Mask role prefixes themselves; compute loss only on assistant response tokens.
        tokens.extend(prefix_ids.iter().map(|&id| id as i64));
        is_assistant.resize(tokens.len(), false);

        tokens.extend(content_ids.iter().map(|&id| id as i64));
        is_assistant.resize(tokens.len(), train_loss);

        if tokens.len() >= len_seq + 1 {
            tokens.truncate(len_seq + 1);
            is_assistant.truncate(len_seq + 1);
            break;
        }
    }

    if tokens.len() < 2 || !is_assistant[1..].iter().any(|&b| b) {
        return None;
    }

    let mut inputs = vec![PAD_ID; len_seq];
    let mut labels = vec![PAD_ID; len_seq];
    for i in 0..(tokens.len() - 1) {
        inputs[i] = tokens[i];
        if is_assistant[i + 1] {
            labels[i] = tokens[i + 1];
        }
    }
    Some((inputs, labels))
}

fn main() {
    type TrainBackend = Autodiff<Cuda>;
    let device = Default::default();

    let config_dir = env::args()
        .nth(1)
        .expect("usage: cargo run --release --bin decoder_only_sft -- configs/minimind");
    let model_cfg: Model = load_toml(&format!("{config_dir}/model.toml"));
    let sft_cfg: SftConfig = load_toml(&format!("{config_dir}/sft.toml"));

    let tokenizer = Tokenizer::from_file(&sft_cfg.train.tokenizer_path)
        .unwrap_or_else(|e| panic!("failed to load tokenizer {}: {e}", sft_cfg.train.tokenizer_path));

    let mut model = DecoderOnlyModel::<TrainBackend>::new(&model_cfg, &device)
        .load_file(&sft_cfg.base_checkpoint, &CompactRecorder::new(), &device)
        .unwrap_or_else(|e| panic!("failed to load base checkpoint {}: {e}", sft_cfg.base_checkpoint));
    let mut optim = AdamWConfig::new().init();
    let loss_fn = CrossEntropyLossConfig::new()
        .with_pad_tokens(Some(vec![PAD_ID as usize]))
        .init(&device);

    let len_seq = model_cfg.len_max_seq;
    let bs = sft_cfg.train.n_batch;
    let log_every = 10usize;
    let save_every = 500usize;

    fs::create_dir_all(&sft_cfg.train.checkpoint_dir).expect("failed to create checkpoint_dir");

    println!(
        "starting streaming SFT: config={config_dir}, epochs={}, n_batch={}, len_seq={}, lr={}",
        sft_cfg.train.epochs, bs, len_seq, sft_cfg.train.learning_rate
    );

    let mut global_step = 0usize;
    let mut t0 = Instant::now();
    let mut steps_since_log = 0usize;

    for epoch in 0..sft_cfg.train.epochs {
        let file = File::open(&sft_cfg.train.data_path)
            .unwrap_or_else(|e| panic!("failed to open {}: {e}", sft_cfg.train.data_path));
        let total_bytes = file.metadata().map(|m| m.len()).unwrap_or(0);
        let reader = BufReader::new(file);
        let mut x_buf: Vec<i64> = Vec::with_capacity(bs * len_seq);
        let mut y_buf: Vec<i64> = Vec::with_capacity(bs * len_seq);
        let mut batch_count = 0usize;
        let mut samples_seen = 0usize;
        let mut bytes_read = 0u64;
        let mut line_idx = 0usize;

        for line in reader.lines() {
            let Ok(line) = line else { continue };
            line_idx += 1;
            bytes_read += line.len() as u64 + 1;
            let Ok(parsed) = serde_json::from_str::<ConversationLine>(&line) else {
                continue;
            };
            let Some((inputs, labels)) = encode_conversation(&parsed, &tokenizer, len_seq) else {
                continue;
            };

            x_buf.extend_from_slice(&inputs);
            y_buf.extend_from_slice(&labels);
            batch_count += 1;
            samples_seen += 1;

            if batch_count < bs {
                continue;
            }

            let x = Tensor::<TrainBackend, 2, Int>::from_data(
                TensorData::new(std::mem::take(&mut x_buf), [bs, len_seq]),
                &device,
            );
            let y = Tensor::<TrainBackend, 1, Int>::from_data(
                TensorData::new(std::mem::take(&mut y_buf), [bs * len_seq]),
                &device,
            );
            batch_count = 0;

            let logits = model
                .forward(x, true)
                .reshape([bs * len_seq, model_cfg.n_vocab]);
            let loss = loss_fn.forward(logits, y);
            let loss_val = loss.clone().into_scalar();

            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optim.step(sft_cfg.train.learning_rate, model, grads);

            global_step += 1;
            steps_since_log += 1;

            if global_step % log_every == 0 {
                let elapsed = t0.elapsed().as_secs_f64();
                let it_s = (steps_since_log as f64) / elapsed.max(1e-6);
                let pct = if total_bytes > 0 {
                    (bytes_read as f64 / total_bytes as f64) * 100.0
                } else {
                    0.0
                };
                println!(
                    "i={line_idx} epoch={epoch} step={global_step} samples={samples_seen} data={:.2}/{:.2}MB ({pct:.2}%) loss={loss_val:.4} ({it_s:.2} it/s)",
                    bytes_read as f64 / 1_048_576.0,
                    total_bytes as f64 / 1_048_576.0
                );
                t0 = Instant::now();
                steps_since_log = 0;
            }
            if global_step % save_every == 0 {
                let ckpt_path = Path::new(&sft_cfg.train.checkpoint_dir)
                    .join(format!("step_{global_step}"));
                model
                    .clone()
                    .save_file(&ckpt_path, &CompactRecorder::new())
                    .expect("failed to save checkpoint");
                println!("saved checkpoint: {}", ckpt_path.display());
            }
        }
    }

    let final_path = Path::new(&sft_cfg.train.checkpoint_dir).join("final");
    model
        .save_file(&final_path, &CompactRecorder::new())
        .expect("failed to save final checkpoint");
    println!("SFT complete, saved final weights to {}", final_path.display());
}
