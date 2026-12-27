//! FLUX.2 klein 4B text-to-image on the Vulkan GPU, end to end: the prompt through the
//! Qwen3 text encoder, the flow-match sampler driving the transformer, and the VAE decoder.
//!
//! Each stage streams its weights from disk when it runs and frees them after, so only one
//! stage's weights are on the device at a time. The memory high-water mark is measured by
//! [`Gpu::device_bytes`] (see `examples/flux2_still.rs`).

use std::path::Path;

use crate::error::{Error, Result};
use crate::flux2::TransformerConfig;
use crate::flux2_gpu::{self, Inputs};
use crate::flux2_sampler;
use crate::flux2_vae::{self, Decoder, PACKED_CHANNELS};
use crate::gpu::{Gpu, Ops};
use crate::qwen3::{self, Config as TextConfig, Weights as TextWeights};
use crate::qwen3_gpu;
use crate::safetensors::Header;
use crate::tokenizer::{chat_user_prompt, Tokenizer};

/// Prompt length the pipeline pads or truncates to (diffusers' `max_sequence_length`).
pub const TEXT_TOKENS: usize = 512;
/// Pad token id of the Qwen3 tokenizer. diffusers pads with it.
const PAD_TOKEN: u32 = 151643;
/// Qwen3 layers whose hidden states make the prompt embedding for klein.
const TEXT_LAYERS: [usize; 3] = [9, 18, 27];

/// The model folder, opened: headers and configs. Weights are read while generating.
pub struct Model {
    transformer_cfg: TransformerConfig,
    transformer: Header,
    text_cfg: TextConfig,
    text: TextWeights,
    tokenizer: Tokenizer,
    vae: Header,
    bn_mean: Vec<f32>,
    bn_var: Vec<f32>,
}

impl Model {
    /// Opens a FLUX.2 klein 4B folder (for example `models/flux2-klein-4b`).
    pub fn open(dir: &Path) -> Result<Model> {
        let transformer_cfg = TransformerConfig::read(dir)?;
        let transformer = Header::read(&dir.join("transformer").join("diffusion_pytorch_model.safetensors"))?;
        crate::flux2::check_transformer(&transformer_cfg, &transformer)?;
        let text_dir = dir.join("text_encoder");
        let text_cfg = TextConfig::read(&text_dir)?;
        let text = TextWeights::open(&text_dir)?;
        let tokenizer = Tokenizer::from_file(&dir.join("tokenizer").join("tokenizer.json"))?;
        let vae = Header::read(&dir.join("vae").join("diffusion_pytorch_model.safetensors"))?;
        let bn_mean = flux2_vae::f32_values(&vae, "bn.running_mean")?;
        let bn_var = flux2_vae::f32_values(&vae, "bn.running_var")?;
        Ok(Model { transformer_cfg, transformer, text_cfg, text, tokenizer, vae, bn_mean, bn_var })
    }

    /// Prompt embeddings `[TEXT_TOKENS, 3 * hidden]`, as diffusers builds them: the chat
    /// template, truncated or padded to 512 tokens, then the hidden states of layers 9, 18
    /// and 27 stacked per token.
    pub fn encode_prompt(&self, gpu: &Gpu, ops: &Ops, prompt: &str) -> Result<Vec<f32>> {
        let mut tokens = self.tokenizer.encode(&chat_user_prompt(prompt))?;
        tokens.truncate(TEXT_TOKENS);
        let valid = tokens.len();
        tokens.resize(TEXT_TOKENS, PAD_TOKEN);
        let states = qwen3_gpu::hidden_states(gpu, ops, &self.text, &self.text_cfg, &tokens, &TEXT_LAYERS, valid)?;
        Ok(qwen3::stack_layers(&states, TEXT_TOKENS, self.text_cfg.hidden_size))
    }

    /// Generates one image of `height` x `width` pixels (both multiples of 16) in `steps`
    /// flow-match steps. `noise` is the packed initial latent, `[(height/16)*(width/16), 128]`.
    /// Returns the decoded image as `[3][height][width]` (CHW), in about `[-1, 1]`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &self,
        gpu: &Gpu,
        ops: &Ops,
        prompt: &str,
        noise: &[f32],
        height: usize,
        width: usize,
        steps: usize,
    ) -> Result<Vec<f32>> {
        let (gh, gw) = (height / 16, width / 16);
        let packed = self.denoise(gpu, ops, prompt, noise, height, width, steps)?;
        let latents = flux2_vae::latents_from_packed(&packed, gh, gw, &self.bn_mean, &self.bn_var);
        let decoder = Decoder::load(gpu, &self.vae)?;
        let image = decoder.decode(gpu, &latents, 2 * gh, 2 * gw);
        decoder.destroy(gpu);
        image
    }

    /// The sampling loop only: the packed latent `[(height/16)*(width/16), 128]` after `steps`
    /// flow-match steps from `noise`, before the batch-norm and the VAE.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise(
        &self,
        gpu: &Gpu,
        ops: &Ops,
        prompt: &str,
        noise: &[f32],
        height: usize,
        width: usize,
        steps: usize,
    ) -> Result<Vec<f32>> {
        if height == 0 || width == 0 || height % 16 != 0 || width % 16 != 0 {
            return Err(Error::Model(format!("image size {width}x{height} must be a multiple of 16 in both sides")));
        }
        let (gh, gw) = (height / 16, width / 16);
        let n = gh * gw;
        if noise.len() != n * PACKED_CHANNELS {
            return Err(Error::Model(format!("noise has {} values, expected {}", noise.len(), n * PACKED_CHANNELS)));
        }

        let embeds = self.encode_prompt(gpu, ops, prompt)?;
        // Position ids as diffusers makes them: image tokens (0, row, col, 0), text (0, 0, 0, index).
        let img_ids: Vec<i64> = (0..gh)
            .flat_map(|r| (0..gw).flat_map(move |c| [0, r as i64, c as i64, 0]))
            .collect();
        let txt_ids: Vec<i64> = (0..TEXT_TOKENS).flat_map(|l| [0, 0, 0, l as i64]).collect();

        // diffusers runs the model in bf16: the latents are bf16 (rounded by the sampler), the
        // timestep is bf16 (0.9554 becomes 0.9570, which changes the time embedding), and the
        // velocity it returns is bf16. Matching those roundings keeps us on the reference's numerics.
        flux2_sampler::sample(noise.to_vec(), steps, n, round_bf16, |x, sigma| {
            let v = flux2_gpu::forward(
                gpu,
                ops,
                &self.transformer,
                &self.transformer_cfg,
                &Inputs { hidden: x, img_ids: &img_ids, encoder: &embeds, txt_ids: &txt_ids, timestep: sigma },
            )?;
            Ok(v.into_iter().map(round_bf16).collect())
        })
    }
}

/// Rounds an f32 to the nearest bf16 value (round half to even), returned as f32.
pub fn round_bf16(v: f32) -> f32 {
    if !v.is_finite() {
        return v;
    }
    let bits = v.to_bits();
    f32::from_bits((bits.wrapping_add(0x7FFF + ((bits >> 16) & 1))) & 0xFFFF_0000)
}

/// Packs a CHW latent `[128][gh][gw]` into the transformer's token order `[gh*gw][128]`.
pub fn pack_noise(chw: &[f32], gh: usize, gw: usize) -> Vec<f32> {
    let n = gh * gw;
    let mut out = vec![0f32; n * PACKED_CHANNELS];
    for t in 0..n {
        for c in 0..PACKED_CHANNELS {
            out[t * PACKED_CHANNELS + c] = chw[c * n + t];
        }
    }
    out
}

/// `count` standard normal values from `seed` (SplitMix64 with Box-Muller). Deterministic
/// for a seed, but not the same stream as torch's generator.
pub fn gaussian_noise(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed;
    let mut next = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    // A uniform value in (0, 1), never exactly 0, so the logarithm is finite.
    let uniform = |u: u64| ((u >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    let mut out = Vec::with_capacity(count + 1);
    while out.len() < count {
        let u1 = uniform(next());
        let u2 = uniform(next());
        let r = (-2.0 * u1.ln()).sqrt();
        let t = 2.0 * std::f64::consts::PI * u2;
        out.push((r * t.cos()) as f32);
        out.push((r * t.sin()) as f32);
    }
    out.truncate(count);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::Instant;

    const PROMPT: &str = "A courier arrives at a rainy station at night";

    fn model_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("models").join("flux2-klein-4b")
    }

    fn read_f32(h: &Header, name: &str) -> Vec<f32> {
        let t = h.get(name).unwrap();
        h.read_bytes(t)
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
        let num: f64 = got.iter().zip(want).map(|(g, w)| ((g - w) as f64).powi(2)).sum();
        let den: f64 = want.iter().map(|w| (*w as f64).powi(2)).sum();
        (num / den).sqrt()
    }

    #[test]
    fn gaussian_noise_is_standard_normal_and_repeatable() {
        let a = gaussian_noise(7, 20_000);
        assert_eq!(a, gaussian_noise(7, 20_000));
        let mean = a.iter().map(|v| f64::from(*v)).sum::<f64>() / a.len() as f64;
        let var = a.iter().map(|v| (f64::from(*v) - mean).powi(2)).sum::<f64>() / a.len() as f64;
        assert!(mean.abs() < 0.03, "mean {mean}");
        assert!((var - 1.0).abs() < 0.05, "variance {var}");
    }

    #[test]
    fn pack_noise_puts_channels_last() {
        // 128 channels on a 1x2 grid, value c*10 + t: CHW element (c, t) sits at c*2 + t.
        let chw: Vec<f32> = (0..PACKED_CHANNELS * 2).map(|i| ((i / 2) * 10 + i % 2) as f32).collect();
        let packed = pack_noise(&chw, 1, 2);
        assert_eq!(packed.len(), 2 * PACKED_CHANNELS);
        for t in 0..2 {
            for c in 0..PACKED_CHANNELS {
                assert_eq!(packed[t * PACKED_CHANNELS + c], (c * 10 + t) as f32, "token {t} channel {c}");
            }
        }
    }

    /// The whole pipeline against diffusers' `Flux2KleinPipeline` at 256 px, 4 steps, from the
    /// same initial noise. Needs the GPU, the weights and the reference from
    /// `tools/refgen/pipeline_ref.py`. `cargo test --release flux2_pipeline -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn matches_diffusers_pipeline_at_256() {
        let dir = model_root();
        let reference = dir.join("refs").join("pipeline_256_courier.safetensors");
        let rh = Header::read(&reference).unwrap();
        let noise = pack_noise(&read_f32(&rh, "noise"), 16, 16);
        let want = read_f32(&rh, "image");

        let gpu = Gpu::open().unwrap();
        let ops = Ops::new(&gpu).unwrap();
        let model = Model::open(&dir).unwrap();
        let t0 = Instant::now();
        let got = model.generate(&gpu, &ops, PROMPT, &noise, 256, 256, 4).unwrap();
        let (_, peak) = gpu.device_bytes();
        println!("pipeline 256x256, 4 steps: {:.1} s, peak device memory {:.2} GiB", t0.elapsed().as_secs_f64(), peak as f64 / (1u64 << 30) as f64);

        assert_eq!(got.len(), want.len());
        let got01: Vec<f32> = got.iter().map(|v| (v * 0.5 + 0.5).clamp(0.0, 1.0)).collect();
        let err = rel_rms(&got01, &want);
        println!("image vs diffusers (0..1 scale): relative RMS {err:.4}");
        // Measured drift, not a bit-level match. diffusers runs bf16 activations throughout and
        // this runs f32 activations: one transformer call differs by 0.0085 at the first step and
        // by 0.03 to 0.04 at later steps, and the four-step image by about 0.19. The images show
        // the same scene (see the test notes in todo.md).
        assert!(err < 0.25, "relative RMS error {err} is too large");
    }
}
