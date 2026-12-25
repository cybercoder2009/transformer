# Transformer with Rust + Burn

From a rust developer perspective

## Knowledge Base
1. [01 - data flow](./docs/01-data-flow.md)
2. [02 - components and implementations](./docs/02-components-and-implementations.md)
3. [03 - assemble decoder only](./docs/03-assemble-decoder-only.md)
4. [04 - post train sft](./docs/04-post-train-sft.md)


## Try Run
- `cargo run --release --bin decoder_only_train -- ./configs/minimind`
- `cargo run --release --bin decoder_only_sft -- ./configs/minimind`
- `cargo run --release --bin decoder_only_infer -- ./configs/minimind "Hows weather today?"`