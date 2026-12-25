# 04 Streaming Training, SFT & Inference Engineering

## 4.1 Decoupling Code and Config

- **`src/config.rs`**: `Model` (pure architectural hyperparameters, no file paths, no `Default`), `Train`, `Infer`.
- **`configs/<model>/`**: `model.toml`, `train.toml`, `sft.toml`, `infer.toml`.
- One shared set of binaries (`src/bin/decoder_only_{train,sft,infer}.rs`) runs any Decoder-only model (LLaMA2, MiniMind, etc.) by passing its config directory as a CLI argument.

## 4.2 Zero-RAM Streaming Data Pipeline

### Pre-train (Packing)
See `src/bin/decoder_only_train.rs`:
- Stream JSONL line by line (`{"text": "..."}`) → encode and append to `token_buf` → slice fixed `bs * (len_seq + 1)` batches (`x = 0..len_seq`, `y = 1..len_seq+1`).
- Constant memory footprint regardless of dataset size (1.2 GB / 32 GB+).

### SFT (Dynamic Multi-Turn Loss Masking)
See `src/bin/decoder_only_sft.rs`:
- Supports both `llama2` (`from`/`value`/`human`) and `minimind` (`role`/`content`/`user`) schemas via `#[serde(alias = "...")]`.
- Tracks a parallel `is_assistant: Vec<bool>` mask so CrossEntropy loss is computed **only on `assistant` answer tokens**; user prompts, role prefixes, and padding use `PAD_ID = 0` ignored via `.with_pad_tokens(Some(vec![0]))`.

### Zero-Overhead Byte Progress
- Reads total file bytes once in `O(1)` via `file.metadata().len()`.
- Accumulates `line.len() as u64 + 1` per line (restoring the `\n` stripped by `BufRead::lines()`) to log `i=<line> data=<readMB>/<totalMB> (<pct>%)`.

## 4.3 Checkpoints & Backends

- **Checkpoints**: Burn built-in `CompactRecorder` (`.mpk`), saved every 500 steps and at completion.
- **Backends** (`Cargo.toml`):
  - `ndarray`: pure CPU, zero driver dependencies, great for local small-model inference and tests
  - `wgpu`: cross-platform GPU (requires Vulkan ICD on Linux)
  - `cuda`: native NVIDIA backend, highest throughput on cloud GPUs (e.g. AutoDL 3090/4090)

## 4.4 Commands

```bash
# Pre-train
cargo run --release --bin decoder_only_train -- configs/minimind

# SFT (instruction fine-tuning)
cargo run --release --bin decoder_only_sft -- configs/minimind

# Inference (temperature + top-k sampling)
cargo run --release --bin decoder_only_infer -- configs/minimind $'user: 什么是人工智能\nassistant: '
```
