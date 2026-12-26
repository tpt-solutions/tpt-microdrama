//! FLUX.2 klein 4B: config parsing and a check that the transformer weights
//! match the architecture before any compute runs.
//!
//! The expected tensor names and shapes are derived from the model's
//! `transformer/config.json`. The check is exact: a missing, extra, or
//! wrongly shaped tensor is an error. The weights come from
//! `models/flux2-klein-4b/` (downloaded, not committed; see `models/`).

use std::path::Path;

use serde::Deserialize;

use crate::error::{Error, Result};
use crate::safetensors::Header;

/// The fields of `transformer/config.json` that set the architecture.
#[derive(Debug, Clone, Deserialize)]
pub struct TransformerConfig {
    pub num_layers: usize,
    pub num_single_layers: usize,
    pub attention_head_dim: usize,
    pub num_attention_heads: usize,
    pub in_channels: usize,
    pub joint_attention_dim: usize,
    pub mlp_ratio: f64,
    pub timestep_guidance_channels: usize,
    pub eps: f64,
    pub rope_theta: f64,
    pub axes_dims_rope: Vec<usize>,
}

impl TransformerConfig {
    /// Hidden width: heads times head dimension.
    pub fn inner_dim(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }

    /// Feed-forward hidden width before the gated (SwiGLU) doubling.
    pub fn mlp_dim(&self) -> usize {
        (self.inner_dim() as f64 * self.mlp_ratio) as usize
    }

    /// Reads `transformer/config.json` from a model directory.
    pub fn read(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("transformer").join("config.json");
        let text = std::fs::read_to_string(&path)?;
        serde_json::from_str(&text)
            .map_err(|e| Error::Model(format!("{}: {e}", path.display())))
    }

    /// Every tensor the transformer must contain, with its shape.
    pub fn expected_tensors(&self) -> Vec<(String, Vec<usize>)> {
        let i = self.inner_dim();
        let m = self.mlp_dim();
        let hd = self.attention_head_dim;
        let mut out: Vec<(String, Vec<usize>)> = vec![
            ("x_embedder.weight".into(), vec![i, self.in_channels]),
            ("context_embedder.weight".into(), vec![i, self.joint_attention_dim]),
            ("proj_out.weight".into(), vec![self.in_channels, i]),
            ("norm_out.linear.weight".into(), vec![2 * i, i]),
            ("double_stream_modulation_img.linear.weight".into(), vec![6 * i, i]),
            ("double_stream_modulation_txt.linear.weight".into(), vec![6 * i, i]),
            ("single_stream_modulation.linear.weight".into(), vec![3 * i, i]),
            (
                "time_guidance_embed.timestep_embedder.linear_1.weight".into(),
                vec![i, self.timestep_guidance_channels],
            ),
            (
                "time_guidance_embed.timestep_embedder.linear_2.weight".into(),
                vec![i, i],
            ),
        ];
        for b in 0..self.num_layers {
            let p = format!("transformer_blocks.{b}");
            for name in [
                "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "attn.to_add_out",
                "attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj",
            ] {
                out.push((format!("{p}.{name}.weight"), vec![i, i]));
            }
            for name in [
                "attn.norm_q", "attn.norm_k", "attn.norm_added_q", "attn.norm_added_k",
            ] {
                out.push((format!("{p}.{name}.weight"), vec![hd]));
            }
            for ff in ["ff", "ff_context"] {
                // Gated feed-forward: the input projection holds both halves.
                out.push((format!("{p}.{ff}.linear_in.weight"), vec![2 * m, i]));
                out.push((format!("{p}.{ff}.linear_out.weight"), vec![i, m]));
            }
        }
        for b in 0..self.num_single_layers {
            let p = format!("single_transformer_blocks.{b}");
            out.push((format!("{p}.attn.to_qkv_mlp_proj.weight"), vec![3 * i + 2 * m, i]));
            out.push((format!("{p}.attn.to_out.weight"), vec![i, i + m]));
            out.push((format!("{p}.attn.norm_q.weight"), vec![hd]));
            out.push((format!("{p}.attn.norm_k.weight"), vec![hd]));
        }
        out.sort();
        out
    }
}

/// Checks that the transformer file holds exactly the expected tensors, with
/// the expected shapes and dtype BF16. Returns the parameter count.
pub fn check_transformer(config: &TransformerConfig, header: &Header) -> Result<u64> {
    let expected = config.expected_tensors();
    let mut problems = Vec::new();

    for (name, shape) in &expected {
        match header.get(name) {
            None => problems.push(format!("missing {name}")),
            Some(t) if &t.shape != shape => {
                problems.push(format!("{name}: shape {:?}, expected {shape:?}", t.shape))
            }
            Some(t) if t.dtype != crate::safetensors::Dtype::BF16 => {
                problems.push(format!("{name}: dtype {:?}, expected BF16", t.dtype))
            }
            Some(_) => {}
        }
    }
    for t in header.tensors() {
        if !expected.iter().any(|(n, _)| n == &t.name) {
            problems.push(format!("unexpected {}", t.name));
        }
    }

    if problems.is_empty() {
        Ok(header.total_params())
    } else {
        let shown: Vec<_> = problems.iter().take(8).cloned().collect();
        Err(Error::Model(format!(
            "transformer does not match the config ({} problems): {}",
            problems.len(),
            shown.join("; ")
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// The FLUX.2 klein 4B config, as published.
    fn klein_4b() -> TransformerConfig {
        TransformerConfig {
            num_layers: 5,
            num_single_layers: 20,
            attention_head_dim: 128,
            num_attention_heads: 24,
            in_channels: 128,
            joint_attention_dim: 7680,
            mlp_ratio: 3.0,
            timestep_guidance_channels: 256,
            eps: 1e-6,
            rope_theta: 2000.0,
            axes_dims_rope: vec![32, 32, 32, 32],
        }
    }

    #[test]
    fn expected_tensor_count_matches_the_published_file() {
        // 9 top-level, 16 per double block, 4 per single block.
        let names = klein_4b().expected_tensors();
        assert_eq!(names.len(), 9 + 5 * 16 + 20 * 4);
    }

    #[test]
    fn derived_widths_match_the_published_shapes() {
        let c = klein_4b();
        assert_eq!(c.inner_dim(), 3072);
        assert_eq!(c.mlp_dim(), 9216);
    }

    #[test]
    fn checks_the_real_weights_when_present() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("flux2-klein-4b");
        let weights = dir.join("transformer").join("diffusion_pytorch_model.safetensors");
        if !weights.exists() {
            eprintln!("skipping: {} not downloaded", weights.display());
            return;
        }
        let config = TransformerConfig::read(&dir).unwrap();
        let header = Header::read(&weights).unwrap();
        let params = check_transformer(&config, &header).unwrap();
        assert!((3_800_000_000..3_950_000_000).contains(&params), "params {params}");
    }
}
