//! tpt-microdrama: local-first orchestration engine for AI-driven vertical
//! short dramas.
//!
//! Pipeline: [`script`] → [`diffusion`] → [`colorist`] → [`typesetter`] →
//! [`export`], with [`mixer`] for audio and [`buffers`] for memory accounting.
//! [`pipeline::render`] runs the stages.
//!
//! The diffusion engine (Phase 3) is not built. Until it is, use
//! [`diffusion::PlaceholderGenerator`] for pipeline runs.

pub mod buffers;
pub mod colorist;
pub mod diffusion;
pub mod error;
pub mod export;
pub mod flux2;
pub mod flux2_gpu;
pub mod flux2_sampler;
pub mod flux2_pipeline;
pub mod flux2_vae;
pub mod gpu;
pub mod frame;
pub mod mixer;
pub mod pipeline;
pub mod png;
pub mod qwen3;
pub mod qwen3_gpu;
pub mod resample;
pub mod safetensors;
pub mod script;
pub mod tokenizer;
pub mod unigram;
pub mod typesetter;
pub mod wan_dit;
pub mod wan_sample;
pub mod wan_pipeline;
pub mod wan_t5;
pub mod wan_vae;

pub use error::{Error, Result};
pub use pipeline::{render, RenderOptions, RenderReport};
pub use script::Script;
