//! The Qwen3 text encoder forward pass on the Vulkan GPU.
//!
//! Mirrors [`crate::qwen3::hidden_states`] step for step. Weights are read as
//! bf16, converted to f32 on the host, and uploaded one tensor at a time, then
//! freed as soon as their op has run. Only one layer's weights are resident,
//! and the activations are a few MB for a prompt of tens of tokens. The host
//! does the embedding lookup; everything after it runs on the GPU.

use std::sync::mpsc::Receiver;

use crate::error::{Error, Result};
use crate::gpu::{Buf, Gpu, Ops};
use crate::qwen3::{Config, Weights};

/// One bf16 weight read ahead of use: its name and its raw bytes.
type Fed = (String, Result<Vec<u8>>);

/// Uploads one projection weight as raw bf16, taken from the reader thread's queue.
/// The GEMM kernel widens it on the device.
fn load_bf16(gpu: &Gpu, feed: &Receiver<Fed>, name: &str) -> Result<Buf> {
    let (got, bytes) = feed
        .recv()
        .map_err(|_| Error::Model("weight reader stopped before the forward pass finished".into()))?;
    if got != name {
        return Err(Error::Model(format!("weight order mismatch: expected {name}, reader sent {got}")));
    }
    gpu.upload_bytes(&bytes?)
}

/// The projection weights in the order [`block`] loads them, for `blocks` layers.
fn bf16_sequence(blocks: usize) -> Vec<String> {
    let mut v = Vec::with_capacity(blocks * 7);
    for l in 0..blocks {
        for suffix in [
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
            "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
        ] {
            v.push(format!("model.layers.{l}.{suffix}.weight"));
        }
    }
    v
}

/// Uploads one named weight as f32.
fn load(gpu: &Gpu, weights: &Weights, name: &str) -> Result<Buf> {
    let (values, _) = weights.f32(name)?;
    gpu.upload_f32(&values)
}

/// Hidden states at the requested layer indices, computed on the GPU. Same
/// meaning as [`crate::qwen3::hidden_states`]: index `k` is the input to layer `k`.
///
/// A reader thread reads the projection weights ahead of use, in the order the
/// layers need them, so file reads overlap the GPU work.
pub fn hidden_states(
    gpu: &Gpu,
    ops: &Ops,
    weights: &Weights,
    cfg: &Config,
    tokens: &[u32],
    layers: &[usize],
    valid: usize,
) -> Result<Vec<Vec<f32>>> {
    let max_layer = layers.iter().copied().max().unwrap_or(0);
    // Blocks that run: layers 0..max_layer. The block at max_layer would only
    // produce an output nothing reads, so it is skipped.
    let blocks = max_layer.min(cfg.num_hidden_layers);
    let names = bf16_sequence(blocks);
    let (tx, rx) = std::sync::mpsc::sync_channel::<Fed>(3);
    std::thread::scope(move |s| {
        s.spawn(move || {
            for name in names {
                let bytes = weights.bf16_bytes(&name).map(|(b, _)| b);
                if tx.send((name, bytes)).is_err() {
                    break; // the consumer stopped early
                }
            }
        });
        let result = run(gpu, ops, weights, cfg, tokens, layers, valid, &rx);
        drop(rx);
        result
    })
}

#[allow(clippy::too_many_arguments)]
fn run(
    gpu: &Gpu,
    ops: &Ops,
    weights: &Weights,
    cfg: &Config,
    tokens: &[u32],
    layers: &[usize],
    valid: usize,
    feed: &Receiver<Fed>,
) -> Result<Vec<Vec<f32>>> {
    let h = cfg.hidden_size;
    let seq = tokens.len();
    let max_layer = layers.iter().copied().max().unwrap_or(0);
    let blocks = max_layer.min(cfg.num_hidden_layers);

    // Host-side embedding gather, then one upload.
    let (embed, embed_shape) = weights.f32("model.embed_tokens.weight")?;
    let mut host = Vec::with_capacity(seq * h);
    for &t in tokens {
        let t = t as usize;
        if t >= embed_shape[0] {
            return Err(crate::error::Error::Model(format!("token {t} outside the vocabulary")));
        }
        host.extend_from_slice(&embed[t * h..(t + 1) * h]);
    }
    drop(embed);
    let mut x = gpu.upload_f32(&host)?;

    let mut saved: Vec<Option<Vec<f32>>> = vec![None; layers.len()];
    for l in 0..=max_layer {
        for (slot, &want) in layers.iter().enumerate() {
            if want == l {
                saved[slot] = Some(gpu.download_f32(&x, seq * h)?);
            }
        }
        if l < blocks {
            x = block(gpu, ops, weights, feed, cfg, l, x, seq, valid)?;
        }
    }
    gpu.free(x);
    Ok(saved.into_iter().map(|s| s.expect("saved above")).collect())
}

/// One decoder layer. Takes the residual stream and returns it updated in place.
/// On error the buffers in flight are not freed; the caller is expected to
/// abandon the whole pass, so this is a leak only on a failure path.
#[allow(clippy::too_many_arguments)]
fn block(
    gpu: &Gpu,
    ops: &Ops,
    weights: &Weights,
    feed: &Receiver<Fed>,
    c: &Config,
    l: usize,
    x: Buf,
    seq: usize,
    valid: usize,
) -> Result<Buf> {
    let h = c.hidden_size;
    let hd = c.head_dim;
    let nh = c.num_attention_heads;
    let nkv = c.num_key_value_heads;
    let inter = c.intermediate_size;
    let p = format!("model.layers.{l}");
    let name = |suffix: &str| format!("{p}.{suffix}");

    // Attention input.
    let ln1 = load(gpu, weights, &name("input_layernorm.weight"))?;
    let hn = ops.rmsnorm(gpu, &x, seq, h, &ln1, c.rms_norm_eps)?;
    gpu.free(ln1);

    let wq = load_bf16(gpu, feed, &name("self_attn.q_proj.weight"))?;
    let q = ops.gemm(gpu, &hn, seq, &wq, nh * hd, h)?;
    gpu.free(wq);
    let wk = load_bf16(gpu, feed, &name("self_attn.k_proj.weight"))?;
    let k = ops.gemm(gpu, &hn, seq, &wk, nkv * hd, h)?;
    gpu.free(wk);
    let wv = load_bf16(gpu, feed, &name("self_attn.v_proj.weight"))?;
    let v = ops.gemm(gpu, &hn, seq, &wv, nkv * hd, h)?;
    gpu.free(wv);
    gpu.free(hn);

    // Per-head query and key norms, then rotary embedding.
    let qn = load(gpu, weights, &name("self_attn.q_norm.weight"))?;
    let q_normed = ops.rmsnorm(gpu, &q, seq * nh, hd, &qn, c.rms_norm_eps)?;
    gpu.free(qn);
    gpu.free(q);
    let kn = load(gpu, weights, &name("self_attn.k_norm.weight"))?;
    let k_normed = ops.rmsnorm(gpu, &k, seq * nkv, hd, &kn, c.rms_norm_eps)?;
    gpu.free(kn);
    gpu.free(k);
    ops.rope(gpu, &q_normed, seq, nh, hd, c.rope_theta)?;
    ops.rope(gpu, &k_normed, seq, nkv, hd, c.rope_theta)?;

    let attn = ops.attention_valid(gpu, &q_normed, &k_normed, &v, (seq, nh, nkv, hd), true, valid)?;
    gpu.free(q_normed);
    gpu.free(k_normed);
    gpu.free(v);

    // Output projection and residual add.
    let wo = load_bf16(gpu, feed, &name("self_attn.o_proj.weight"))?;
    let o = ops.gemm(gpu, &attn, seq, &wo, h, nh * hd)?;
    gpu.free(wo);
    gpu.free(attn);
    ops.add_assign(gpu, &x, &o, seq * h)?;
    gpu.free(o);

    // Feed-forward with SiLU gating and residual add.
    let ln2 = load(gpu, weights, &name("post_attention_layernorm.weight"))?;
    let hn2 = ops.rmsnorm(gpu, &x, seq, h, &ln2, c.rms_norm_eps)?;
    gpu.free(ln2);
    let wg = load_bf16(gpu, feed, &name("mlp.gate_proj.weight"))?;
    let gate = ops.gemm(gpu, &hn2, seq, &wg, inter, h)?;
    gpu.free(wg);
    let wu = load_bf16(gpu, feed, &name("mlp.up_proj.weight"))?;
    let up = ops.gemm(gpu, &hn2, seq, &wu, inter, h)?;
    gpu.free(wu);
    gpu.free(hn2);
    ops.silu_mul(gpu, &gate, &up, seq * inter)?;
    gpu.free(up);
    let wd = load_bf16(gpu, feed, &name("mlp.down_proj.weight"))?;
    let down = ops.gemm(gpu, &gate, seq, &wd, h, inter)?;
    gpu.free(wd);
    gpu.free(gate);
    ops.add_assign(gpu, &x, &down, seq * h)?;
    gpu.free(down);
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen3::stack_layers;
    use std::path::PathBuf;

    /// Full GPU forward against diffusers' reference. Needs the GPU, the
    /// weights and the reference; takes a while, so it runs on request:
    /// `cargo test --release qwen3_gpu -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn matches_diffusers_hidden_states() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("flux2-klein-4b");
        let reference = dir.join("refs").join("text_encoder_courier.safetensors");
        let enc = dir.join("text_encoder");
        if !reference.exists() || !enc.exists() {
            eprintln!("skipping: weights or reference not present");
            return;
        }
        let gpu = match Gpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: {e}");
                return;
            }
        };
        let ops = Ops::new(&gpu).unwrap();
        let cfg = Config::read(&enc).unwrap();
        let weights = Weights::open(&enc).unwrap();
        // All 512 positions, as diffusers returns them: the tail is padding, which the
        // attention must skip (only the first `valid` keys are real).
        let rh = crate::safetensors::Header::read(&reference).unwrap();
        let ids: Vec<u32> = {
            let t = rh.get("input_ids").unwrap();
            rh.read_bytes(t).unwrap().chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32).collect()
        };
        let valid = {
            let t = rh.get("attention_mask").unwrap();
            rh.read_bytes(t).unwrap().chunks_exact(8).filter(|c| c[0] == 1).count()
        };
        let reference_embeds: Vec<f32> = {
            let t = rh.get("prompt_embeds").unwrap();
            rh.read_bytes(t).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        let seq = ids.len();
        let width = 3 * cfg.hidden_size;

        let t0 = std::time::Instant::now();
        let layers = [9usize, 18, 27];
        let states = hidden_states(&gpu, &ops, &weights, &cfg, &ids, &layers, valid).unwrap();
        let ours = stack_layers(&states, seq, cfg.hidden_size);
        eprintln!("gpu forward: {:.1} s on {}", t0.elapsed().as_secs_f64(), gpu.device_name);

        let rel_over = |range: std::ops::Range<usize>| {
            let (mut err2, mut ref2) = (0f64, 0f64);
            for i in range {
                err2 += f64::from(ours[i] - reference_embeds[i]).powi(2);
                ref2 += f64::from(reference_embeds[i]).powi(2);
            }
            (err2 / ref2).sqrt()
        };
        let real = rel_over(0..valid * width);
        let padded = rel_over(valid * width..seq * width);
        eprintln!("gpu qwen3 vs diffusers: relative RMS {real:.5} over {valid} real tokens, {padded:.5} over padding");
        assert!(real < 0.02, "relative RMS error over real tokens {real}");
        // Padding rows are about 40x smaller than real rows. diffusers run against itself
        // (the stored reference against a second pipeline run) differs by about 0.15 there.
        assert!(padded < 0.2, "relative RMS error over padding {padded}");
    }
}
