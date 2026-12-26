//! Qwen3 text encoder (the FLUX.2 klein 4B encoder), CPU reference in f32.
//!
//! This is the correctness baseline for the Vulkan kernels. Weights are read
//! from the bf16 shards one tensor at a time and converted to f32, so memory
//! holds one layer at a time, not the whole 8 GB model.
//!
//! Only the real (unpadded) tokens are run. Attention is causal, so padding
//! after them cannot change their outputs.

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;

use crate::error::{Error, Result};
use crate::safetensors::{Dtype, Header};

/// Fields of the encoder's `config.json` that set the architecture.
#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
}

impl Config {
    pub fn read(dir: &Path) -> Result<Config> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)?;
        serde_json::from_str(&text).map_err(|e| Error::Model(format!("{}: {e}", path.display())))
    }
}

/// The sharded safetensors weights of one model directory, read through its index.
pub struct Weights {
    /// One parsed header per shard file.
    shards: Vec<Header>,
    /// Tensor name to its index in `shards`.
    shard_of: HashMap<String, usize>,
}

#[derive(Deserialize)]
struct Index {
    weight_map: HashMap<String, String>,
}

impl Weights {
    pub fn open(dir: &Path) -> Result<Weights> {
        let index_path = dir.join("model.safetensors.index.json");
        let text = std::fs::read_to_string(&index_path)?;
        let index: Index = serde_json::from_str(&text)
            .map_err(|e| Error::Model(format!("{}: {e}", index_path.display())))?;
        let mut shards: Vec<Header> = Vec::new();
        let mut shard_index: HashMap<String, usize> = HashMap::new();
        let mut shard_of = HashMap::with_capacity(index.weight_map.len());
        for (name, file) in index.weight_map {
            let i = match shard_index.get(&file) {
                Some(&i) => i,
                None => {
                    shards.push(Header::read(&dir.join(&file))?);
                    shard_index.insert(file, shards.len() - 1);
                    shards.len() - 1
                }
            };
            shard_of.insert(name, i);
        }
        Ok(Weights { shards, shard_of })
    }

    /// Reads a bf16 tensor as its raw little-endian bytes, with its shape.
    /// Nothing is converted, so the bytes can go straight to the device.
    pub fn bf16_bytes(&self, name: &str) -> Result<(Vec<u8>, Vec<usize>)> {
        let shard = *self
            .shard_of
            .get(name)
            .ok_or_else(|| Error::Model(format!("weight '{name}' not in the index")))?;
        let header = &self.shards[shard];
        let info = header
            .get(name)
            .ok_or_else(|| Error::Model(format!("weight '{name}' missing from its shard")))?;
        if info.dtype != Dtype::BF16 {
            return Err(Error::Model(format!("weight '{name}' is {:?}, expected BF16", info.dtype)));
        }
        Ok((header.read_bytes(info)?, info.shape.clone()))
    }

    /// Reads a bf16 tensor as f32, with its shape.
    pub fn f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let shard = *self
            .shard_of
            .get(name)
            .ok_or_else(|| Error::Model(format!("weight '{name}' not in the index")))?;
        let header = &self.shards[shard];
        let info = header
            .get(name)
            .ok_or_else(|| Error::Model(format!("weight '{name}' missing from its shard")))?;
        if info.dtype != Dtype::BF16 {
            return Err(Error::Model(format!("weight '{name}' is {:?}, expected BF16", info.dtype)));
        }
        let bytes = header.read_bytes(info)?;
        let values = bytes
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect();
        Ok((values, info.shape.clone()))
    }
}

/// `y = W x` for a row-major weight `[out, in]`, applied to `rows` rows of `x` (`[rows, in]`).
pub(crate) fn linear(x: &[f32], rows: usize, w: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut y = vec![0f32; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        for o in 0..out_dim {
            let wr = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = 0f32;
            for (a, b) in xr.iter().zip(wr) {
                acc += a * b;
            }
            y[r * out_dim + o] = acc;
        }
    }
    y
}

/// RMSNorm over each row of width `dim`, scaled by `weight`.
pub(crate) fn rms_norm(x: &mut [f32], dim: usize, weight: &[f32], eps: f32) {
    for row in x.chunks_exact_mut(dim) {
        let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        for (v, w) in row.iter_mut().zip(weight) {
            *v = *v * inv * w;
        }
    }
}

pub(crate) fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// Hidden states of the encoder at the requested layer indices.
///
/// Index `k` means the input to layer `k` (so `0` is the embedding output),
/// matching `output_hidden_states` in transformers. Returns one
/// `[tokens, hidden]` matrix per requested index, in the order given.
pub fn hidden_states(
    weights: &Weights,
    config: &Config,
    tokens: &[u32],
    layers: &[usize],
) -> Result<Vec<Vec<f32>>> {
    let h = config.hidden_size;
    let seq = tokens.len();
    let max_layer = layers.iter().copied().max().unwrap_or(0);
    if max_layer > config.num_hidden_layers {
        return Err(Error::Model(format!("layer {max_layer} is past the model's end")));
    }

    // Embedding rows for the given tokens.
    let (embed, embed_shape) = weights.f32("model.embed_tokens.weight")?;
    let mut x = Vec::with_capacity(seq * h);
    for &t in tokens {
        let t = t as usize;
        if t >= embed_shape[0] {
            return Err(Error::Model(format!("token {t} outside the vocabulary")));
        }
        x.extend_from_slice(&embed[t * h..(t + 1) * h]);
    }
    drop(embed);

    let mut saved: HashMap<usize, Vec<f32>> = HashMap::new();
    for l in 0..=max_layer {
        if layers.contains(&l) {
            saved.insert(l, x.clone());
        }
        if l < config.num_hidden_layers {
            x = block(weights, config, l, &x, seq)?;
        }
    }
    Ok(layers.iter().map(|l| saved.remove(l).expect("saved above")).collect())
}

/// One decoder layer, in place on `x` (`[seq, hidden]`).
fn block(weights: &Weights, c: &Config, l: usize, x: &[f32], seq: usize) -> Result<Vec<f32>> {
    let h = c.hidden_size;
    let hd = c.head_dim;
    let nh = c.num_attention_heads;
    let nkv = c.num_key_value_heads;
    let p = format!("model.layers.{l}");
    let get = |suffix: &str| weights.f32(&format!("{p}.{suffix}"));

    let (ln1, _) = get("input_layernorm.weight")?;
    let mut hn = x.to_vec();
    rms_norm(&mut hn, h, &ln1, c.rms_norm_eps);

    let (wq, _) = get("self_attn.q_proj.weight")?;
    let (wk, _) = get("self_attn.k_proj.weight")?;
    let (wv, _) = get("self_attn.v_proj.weight")?;
    let mut q = linear(&hn, seq, &wq, nh * hd, h);
    let mut k = linear(&hn, seq, &wk, nkv * hd, h);
    let v = linear(&hn, seq, &wv, nkv * hd, h);
    drop((wq, wk, wv));

    // Per-head RMSNorm of queries and keys, then rotary embedding.
    let (qn, _) = get("self_attn.q_norm.weight")?;
    let (kn, _) = get("self_attn.k_norm.weight")?;
    rms_norm(&mut q, hd, &qn, c.rms_norm_eps);
    rms_norm(&mut k, hd, &kn, c.rms_norm_eps);
    rope(&mut q, seq, nh, hd, c.rope_theta);
    rope(&mut k, seq, nkv, hd, c.rope_theta);

    let attn = causal_attention(&q, &k, &v, seq, nh, nkv, hd);

    let (wo, _) = get("self_attn.o_proj.weight")?;
    let proj = linear(&attn, seq, &wo, h, nh * hd);
    let mut x: Vec<f32> = x.iter().zip(&proj).map(|(a, b)| a + b).collect();
    drop(wo);

    // Feed-forward with SiLU gating.
    let (ln2, _) = get("post_attention_layernorm.weight")?;
    let mut hn2 = x.clone();
    rms_norm(&mut hn2, h, &ln2, c.rms_norm_eps);
    let inter = c.intermediate_size;
    let (wg, _) = get("mlp.gate_proj.weight")?;
    let (wu, _) = get("mlp.up_proj.weight")?;
    let gate = linear(&hn2, seq, &wg, inter, h);
    let up = linear(&hn2, seq, &wu, inter, h);
    drop((wg, wu));
    let act: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
    let (wd, _) = get("mlp.down_proj.weight")?;
    let down = linear(&act, seq, &wd, h, inter);
    for (xv, d) in x.iter_mut().zip(&down) {
        *xv += d;
    }
    Ok(x)
}

/// Causal grouped-query attention. `q` is `[seq, nh, hd]`, `k` and `v` are
/// `[seq, nkv, hd]`; the result is `[seq, nh, hd]`.
pub(crate) fn causal_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
) -> Vec<f32> {
    let group = nh / nkv;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut attn = vec![0f32; seq * nh * hd];
    let mut scores = vec![0f32; seq];
    for head in 0..nh {
        let kv = head / group;
        for i in 0..seq {
            let qi = &q[(i * nh + head) * hd..(i * nh + head + 1) * hd];
            let mut max = f32::NEG_INFINITY;
            for j in 0..=i {
                let kj = &k[(j * nkv + kv) * hd..(j * nkv + kv + 1) * hd];
                let s: f32 = qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale;
                scores[j] = s;
                max = max.max(s);
            }
            let mut denom = 0f32;
            for s in scores[..=i].iter_mut() {
                *s = (*s - max).exp();
                denom += *s;
            }
            let out = &mut attn[(i * nh + head) * hd..(i * nh + head + 1) * hd];
            for j in 0..=i {
                let w = scores[j] / denom;
                let vj = &v[(j * nkv + kv) * hd..(j * nkv + kv + 1) * hd];
                for (o, vv) in out.iter_mut().zip(vj) {
                    *o += w * vv;
                }
            }
        }
    }

    attn
}

/// Rotary embedding in the "rotate half" layout, positions `0..seq`.
pub(crate) fn rope(v: &mut [f32], seq: usize, heads: usize, hd: usize, theta: f32) {
    let half = hd / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / hd as f32))
        .collect();
    for pos in 0..seq {
        for head in 0..heads {
            let base = (pos * heads + head) * hd;
            for i in 0..half {
                let angle = pos as f32 * inv_freq[i];
                let (s, c) = angle.sin_cos();
                let x1 = v[base + i];
                let x2 = v[base + half + i];
                v[base + i] = x1 * c - x2 * s;
                v[base + half + i] = x2 * c + x1 * s;
            }
        }
    }
}

/// Stacks the requested layers the way the FLUX.2 pipeline does: for each
/// token, the layers' vectors are concatenated in the order given.
pub fn stack_layers(per_layer: &[Vec<f32>], seq: usize, hidden: usize) -> Vec<f32> {
    let mut out = vec![0f32; seq * hidden * per_layer.len()];
    for (c, layer) in per_layer.iter().enumerate() {
        for t in 0..seq {
            let dst = t * hidden * per_layer.len() + c * hidden;
            out[dst..dst + hidden].copy_from_slice(&layer[t * hidden..(t + 1) * hidden]);
        }
    }
    out
}

/// Test-only fixture shared with the GPU tests.
#[cfg(test)]
/// The real tokens of the courier reference, and its prompt embeddings
/// flattened to `[real tokens, 3 * hidden]` (the reference pads to 512).
pub(crate) fn courier_reference(path: &std::path::Path) -> Option<(Vec<u32>, Vec<f32>)> {
    let refh = Header::read(path).ok()?;
    let read_i64 = |name: &str| -> Vec<i64> {
        let t = refh.get(name).unwrap();
        refh.read_bytes(t)
            .unwrap()
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let ids = read_i64("input_ids");
    let mask = read_i64("attention_mask");
    let tokens: Vec<u32> = ids
        .iter()
        .zip(&mask)
        .filter(|(_, &m)| m == 1)
        .map(|(&i, _)| i as u32)
        .collect();
    let width = 3 * 2560;
    let t = refh.get("prompt_embeds").unwrap();
    let all: Vec<f32> = refh
        .read_bytes(t)
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let embeds = all[..tokens.len() * width].to_vec();
    Some((tokens, embeds))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn model_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("flux2-klein-4b")
    }

    #[test]
    fn stack_layers_orders_channels_per_token() {
        // Two layers, two tokens, width 2: token 0 gets [layer0 | layer1].
        let a = vec![1.0, 2.0, 3.0, 4.0];
        let b = vec![10.0, 20.0, 30.0, 40.0];
        let s = stack_layers(&[a, b], 2, 2);
        assert_eq!(s, vec![1.0, 2.0, 10.0, 20.0, 3.0, 4.0, 30.0, 40.0]);
    }

    #[test]
    fn rope_at_position_zero_is_identity() {
        let mut v = vec![1.0, 2.0, 3.0, 4.0];
        rope(&mut v, 1, 1, 4, 10_000.0);
        assert_eq!(v, vec![1.0, 2.0, 3.0, 4.0]);
    }

    /// Full CPU forward against diffusers' reference hidden states. Slow (about a
    /// minute in release), so it only runs on request:
    /// `cargo test --release qwen3 -- --ignored`.
    #[test]
    #[ignore]
    fn matches_diffusers_hidden_states() {
        let dir = model_dir();
        let reference = dir.join("refs").join("text_encoder_courier.safetensors");
        if !reference.exists() {
            eprintln!("skipping: reference not generated");
            return;
        }
        let enc = dir.join("text_encoder");
        let cfg = Config::read(&enc).unwrap();
        let weights = Weights::open(&enc).unwrap();

        let (tokens, reference_embeds) = courier_reference(&reference).unwrap();
        let seq = tokens.len();
        let width = 3 * cfg.hidden_size;

        let layers = [9usize, 18, 27];
        let states = hidden_states(&weights, &cfg, &tokens, &layers).unwrap();
        let ours = stack_layers(&states, seq, cfg.hidden_size);

        // Compare only the real rows; the reference's rows are 512 tokens wide.
        let mut err2 = 0f64;
        let mut ref2 = 0f64;
        let mut max_abs = 0f32;
        for t in 0..seq {
            for j in 0..width {
                let a = ours[t * width + j];
                let b = reference_embeds[t * width + j];
                max_abs = max_abs.max((a - b).abs());
                err2 += f64::from(a - b).powi(2);
                ref2 += f64::from(b).powi(2);
            }
        }
        let rel = (err2 / ref2).sqrt();
        eprintln!("qwen3 vs diffusers: max abs {max_abs:.4}, relative RMS {rel:.5}");
        // The reference ran in bf16; this runs in f32. Expect bf16-level error.
        assert!(rel < 0.02, "relative RMS error {rel}");
    }
}
