# MuMA-ToM Rust Implementation

<!-- product-intro-video -->
<a href="https://github.com/awdemos/muma-tom-rust/releases/download/intro-video/awdemos-muma-tom-rust-intro.mp4"><img src="https://github.com/awdemos/muma-tom-rust/releases/download/intro-video/awdemos-muma-tom-rust-preview.gif" alt="MuMA-ToM Rust intro video preview (click for full video with sound)" width="100%"></a>

<p align="center"><a href="https://github.com/awdemos/muma-tom-rust/releases/download/intro-video/awdemos-muma-tom-rust-intro.mp4">Watch or download the intro video with sound (MP4)</a> | <a href="https://github.com/awdemos/muma-tom-rust/releases/download/intro-video/awdemos-muma-tom-rust-poster.jpg">Poster image</a></p>
<!-- /product-intro-video -->


A Rust implementation of the MuMA-ToM benchmark and the LIMP model, which use video and language to infer what multiple agents in a scene believe and intend. The crate builds both a library (`src/lib.rs`) and a command-line binary (`src/main.rs`).

## What it does

Theory of Mind means reasoning about what other people believe and want, even when that differs from what is actually true. MuMA-ToM extends that idea to several agents at once, using video and text rather than text alone.

This repository provides:

- A benchmark runner and data loading code for MuMA-ToM.
- The LIMP model (Language model-based Inverse Multi-agent Planning): multi-modal fusion of video and text, parsing of candidate hypotheses, and Bayesian inverse planning over them.
- API clients for OpenAI and Google Gemini models. A VLM, or vision-language model, is a model that accepts images or video as well as text; the clients in `src/api_clients` are what talk to those models. See that directory for the current model identifiers.
- Inverse planning likelihood code, metrics, shared data models, configuration, and error types.

Inverse planning here means working backwards from observed behaviour to the goals that would best explain it. Multi-modal fusion means combining the video-derived and text-derived evidence into a single input for the language model.

## Prerequisites

- A Rust toolchain that supports edition 2021 (install with rustup, which provides `cargo`).
- FFmpeg, if you build with video processing enabled. The `video-rs` dependency is optional in `Cargo.toml` and its comment notes the FFmpeg requirement.

## Build and test

```bash
cargo build
cargo test
```

The default feature set is `full`.

Benchmark data is not included in this repository. You need to obtain the MuMA-ToM dataset from the upstream project (see References) and point the code at it yourself. Run `cargo run -- --help` to see the command-line options available in your build.

## Configuration

The crate uses `dotenvy`, so a `.env` file in the working directory is read at startup. Create one by hand with the keys for the providers you intend to use:

```bash
OPENAI_API_KEY=sk-your-openai-key-here
GEMINI_API_KEY=AIza-your-gemini-key-here
```

## Layout

```
src/
├── api_clients/        # OpenAI and Gemini clients, plus a unified gateway
│   ├── openai.rs
│   ├── gemini.rs
│   └── unified.rs
├── benchmark/          # Benchmark runner and data loading
├── fusion/             # Multi-modal fusion, including video handling
├── inverse_planning/   # Bayesian inverse planning and likelihood
├── hypothesis.rs       # Hypothesis parsing
├── metrics.rs          # Scoring
├── models.rs           # Core data models
├── config.rs           # Configuration
├── error.rs            # Error types
├── utils.rs            # Utilities
├── lib.rs              # Library entry point
└── main.rs             # Binary entry point
```

## The benchmark

The figures below describe the benchmark as published in the paper, not anything shipped in this repository.

According to arXiv:2408.12574, MuMA-ToM consists of 225 multi-agent social interactions in household environments and 900 multiple-choice questions, split evenly across three question types:

1. Belief inference: what an agent believes about a physical state.
2. Social goal inference: whether an agent is helping, hindering, or acting independently.
3. Belief of goal inference: what one agent believes about another agent's goal.

## License

CC BY 4.0. See the LICENSE file for details.

## References

- Paper: [MuMA-ToM: Multi-modal Multi-Agent Theory of Mind](https://arxiv.org/abs/2408.12574v1)
- Original implementation: https://github.com/SCAI-JHU/MuMA-ToM
- This repository: https://github.com/awdemos/muma-tom-rust (note that the `repository` field in `Cargo.toml` still contains a placeholder URL)
