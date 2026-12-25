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
struct CorpusLine {
    text: String,
}

fn load_toml<T: for<'de> Deserialize<'de>>(path: &str) -> T {
    let content = fs::read_to_string(path).unwrap_or_else(|e| panic!("{path} err-read={e}"));
    toml::from_str(&content).unwrap_or_else(|e| panic!("{path} err-parse={e}"))
}

fn main() {

    type Backend = Autodiff<Cuda>;
    let device = Default::default();

    let config_dir = env::args().nth(1).expect("missing config_dir");
    let model_cfg: Model = load_toml(&format!("{config_dir}/model.toml"));
    let train_cfg: Train = load_toml(&format!("{config_dir}/train.toml"));

    let tokenizer = Tokenizer::from_file(&train_cfg.tokenizer_path)
        .unwrap_or_else(|_| panic!("load tokenizer err-{} ", train_cfg.tokenizer_path));

    let mut model = DecoderOnlyModel::<Backend>::new(&model_cfg, &device);
    let mut optim = AdamWConfig::new().init();
    let loss_fn = CrossEntropyLossConfig::new().init(&device);

    let len_seq = model_cfg.len_max_seq;
    let bs = train_cfg.n_batch;
    let chunk_size = len_seq + 1;
    let log_every = 10usize;
    let save_every = 500usize;

    fs::create_dir_all(&train_cfg.checkpoint_dir).expect("checkpoint_dir err-create");

    println!(
        "training config={config_dir}, epochs={}, n_batch={}, len_seq={}, lr={}",
        train_cfg.epochs, bs, len_seq, train_cfg.learning_rate
    );

    let mut global_step = 0usize;
    let mut t0 = Instant::now();
    let mut steps_since_log = 0usize;

    for epoch in 0..train_cfg.epochs {
        let file = File::open(&train_cfg.data_path)
            .unwrap_or_else(|e| panic!("failed to open {}: {e}", train_cfg.data_path));
        let total_bytes = file.metadata().map(|m| m.len()).unwrap_or(0);
        let reader = BufReader::new(file);
        let mut token_buf: Vec<i64> = Vec::with_capacity(bs * chunk_size * 2);
        let mut chunks_seen = 0usize;
        let mut bytes_read = 0u64;
        let mut line_idx = 0usize;

        for line in reader.lines() {
            let Ok(line) = line else { continue };
            line_idx += 1;
            bytes_read += line.len() as u64 + 1;
            let Ok(parsed) = serde_json::from_str::<CorpusLine>(&line) else {
                continue;
            };
            let Ok(enc) = tokenizer.encode(parsed.text.as_str(), false) else {
                continue;
            };
            token_buf.extend(enc.get_ids().iter().map(|&id| id as i64));

            while token_buf.len() >= bs * chunk_size {
                let mut x_data = Vec::with_capacity(bs * len_seq);
                let mut y_data = Vec::with_capacity(bs * len_seq);

                for b in 0..bs {
                    let start = b * chunk_size;
                    x_data.extend_from_slice(&token_buf[start..start + len_seq]);
                    y_data.extend_from_slice(&token_buf[start + 1..start + len_seq + 1]);
                }
                token_buf.drain(0..bs * chunk_size);
                chunks_seen += bs;

                let x = Tensor::<Backend, 2, Int>::from_data(
                    TensorData::new(x_data, [bs, len_seq]),
                    &device,
                );
                let y = Tensor::<Backend, 1, Int>::from_data(
                    TensorData::new(y_data, [bs * len_seq]),
                    &device,
                );

                let logits = model
                    .forward(x, true)
                    .reshape([bs * len_seq, model_cfg.n_vocab]);
                let loss = loss_fn.forward(logits, y);
                let loss_val = loss.clone().into_scalar();

                let grads = loss.backward();
                let grads = GradientsParams::from_grads(grads, &model);
                model = optim.step(train_cfg.learning_rate, model, grads);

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
                        "i={line_idx} epoch={epoch} step={global_step} chunks={chunks_seen} data={:.2}/{:.2}MB ({pct:.2}%) loss={loss_val:.4} ({it_s:.2} it/s)",
                        bytes_read as f64 / 1_048_576.0,
                        total_bytes as f64 / 1_048_576.0
                    );
                    t0 = Instant::now();
                    steps_since_log = 0;
                }
                if global_step % save_every == 0 {
                    let ckpt_path = Path::new(&train_cfg.checkpoint_dir)
                        .join(format!("step_{global_step}"));
                    model
                        .clone()
                        .save_file(&ckpt_path, &CompactRecorder::new())
                        .expect("failed to save checkpoint");
                    println!("saved checkpoint: {}", ckpt_path.display());
                }
            }
        }
    }

    let final_path = Path::new(&train_cfg.checkpoint_dir).join("final");
    model
        .save_file(&final_path, &CompactRecorder::new())
        .expect("failed to save final checkpoint");
    println!("training complete, saved final weights to {}", final_path.display());
}
