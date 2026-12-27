//! The Wan2.1 T2V 1.3B diffusion transformer on the Vulkan GPU.
//!
//! Mirrors `tools/refgen/dit_ref.py`, which follows Wan's native forward pass step for step.
//! The large weight matrices are converted once to bf16 and stay resident (about 2.8 GB), so a
//! denoising step does not re-read the 5.7 GB checkpoint. Small vectors (biases, norm weights,
//! modulation, time embedding) stay on the host and are uploaded when an op needs them.
//!
//! Per step, the host computes the time embedding and the adaLN modulation vectors, builds
//! the rotary tables and patchifies the latent; the GPU runs everything else.

use std::collections::HashMap;
use std::path::Path;

use crate::error::{Error, Result};
use crate::gpu::{Buf, Gpu, Kernel, Ops};
use crate::safetensors::Header;

pub const DIM: usize = 1536;
const HEADS: usize = 12;
const HD: usize = 128;
const FFN: usize = 8960;
const LAYERS: usize = 30;
const EPS: f32 = 1e-6;
/// Width of the text context the transformer reads (umT5 output, zero-padded to 512).
pub const TEXT_TOKENS: usize = 512;
const TEXT_DIM: usize = 4096;
const FREQ_DIM: usize = 256;
/// Latent channels, and the values per token after 1x2x2 patching.
pub const LATENT_CHANNELS: usize = 16;
const PATCH_FEATS: usize = LATENT_CHANNELS * 4;

const CHECKPOINT: &str = "diffusion_pytorch_model.safetensors";
const BIAS_ADD: &[u8] = include_bytes!("../shaders/bias_add.spv");
const GELU: &[u8] = include_bytes!("../shaders/gelu.spv");

pub struct Dit {
    ops: Ops,
    bias_add: Kernel,
    gelu: Kernel,
    /// Matrices as bf16 raw bytes on the device, by checkpoint name.
    mats: HashMap<String, Buf>,
    /// Vectors and time-embedding weights on the host, f32, by checkpoint name.
    small: HashMap<String, Vec<f32>>,
    /// Shape of each host vector, for the matrices that are kept on the host.
    shapes: HashMap<String, Vec<usize>>,
}

impl Dit {
    /// Loads every weight of the checkpoint in `dir`. Fails if the GPU has no cooperative
    /// matrices, since the attention and GEMM kernels need them.
    pub fn open(gpu: &Gpu, dir: &Path) -> Result<Dit> {
        if !gpu.coopmat {
            return Err(Error::Model("the Wan transformer needs cooperative-matrix support".into()));
        }
        let header = Header::read(&dir.join(CHECKPOINT))?;
        let mut mats = HashMap::new();
        let mut small = HashMap::new();
        let mut shapes = HashMap::new();
        for t in header.tensors() {
            let values = f32_values(&header.read_bytes(t)?);
            let host_only = t.name.starts_with("time_") || t.shape.len() < 2 || t.name.ends_with(".bias");
            if host_only || t.name.ends_with(".modulation") {
                shapes.insert(t.name.clone(), t.shape.clone());
                small.insert(t.name.clone(), values);
            } else {
                // Patch embedding is [DIM, 16, 1, 2, 2]: flatten to [DIM, 64], the order patchify writes.
                mats.insert(t.name.clone(), gpu.upload_bytes(&bf16_bytes(&values))?);
            }
        }
        Ok(Dit {
            ops: Ops::new(gpu)?,
            bias_add: gpu.kernel(BIAS_ADD, 2, 8)?,
            gelu: gpu.kernel(GELU, 1, 4)?,
            mats,
            small,
            shapes,
        })
    }

    pub fn destroy(self, gpu: &Gpu) {
        for (_, b) in self.mats {
            gpu.free(b);
        }
        self.bias_add.destroy(gpu);
        self.gelu.destroy(gpu);
        self.ops.destroy(gpu);
    }

    /// Predicted noise for a latent `[16][frames][height][width]` (CHW-major, latent sizes;
    /// height and width even) at timestep `t`, given the text encoder's `[512][4096]` states.
    pub fn predict(
        &self,
        gpu: &Gpu,
        latent: &[f32],
        (frames, height, width): (usize, usize, usize),
        t: f32,
        context: &[f32],
    ) -> Result<Vec<f32>> {
        if height % 2 != 0 || width % 2 != 0 || latent.len() != LATENT_CHANNELS * frames * height * width {
            return Err(Error::Model("latent shape does not fit the 1x2x2 patching".into()));
        }
        let (ph, pw) = (height / 2, width / 2);
        let seq = frames * ph * pw;

        // Time embedding and the six modulation vectors of each block, on the host.
        let e = self.time_embedding(t)?;
        let e0 = self.matvec_small("time_projection.1.weight", Some("time_projection.1.bias"), &silu(&e))?;

        // Patch embedding.
        let tokens = patchify(latent, frames, height, width);
        let x_in = gpu.upload_f32(&tokens)?;
        let mut x = self.linear_mat(gpu, &x_in, seq, "patch_embedding.weight", Some("patch_embedding.bias"), PATCH_FEATS, DIM)?;
        gpu.free(x_in);

        // Text embedding: linear, GELU (tanh), linear.
        let ctx_in = gpu.upload_f32(context)?;
        let c = self.linear_mat(gpu, &ctx_in, TEXT_TOKENS, "text_embedding.0.weight", Some("text_embedding.0.bias"), TEXT_DIM, DIM)?;
        gpu.free(ctx_in);
        self.gelu_in_place(gpu, &c, TEXT_TOKENS * DIM)?;
        let c2 = self.linear_mat(gpu, &c, TEXT_TOKENS, "text_embedding.2.weight", Some("text_embedding.2.bias"), DIM, DIM)?;
        gpu.free(c);
        let c = c2;

        let (cos, sin) = rope_tables(frames, ph, pw);
        let cos_b = gpu.upload_f32(&cos)?;
        let sin_b = gpu.upload_f32(&sin)?;

        for b in 0..LAYERS {
            x = self.block(gpu, x, b, &e0, &c, (seq, &cos_b, &sin_b))?;
        }
        gpu.free(c);
        gpu.free(cos_b);
        gpu.free(sin_b);

        // Head: adaLN modulation from the time embedding, then a linear layer to 64 values per token.
        let head_mod = self.modulation_rows("head.modulation", &e, 2)?;
        let y = self.ln_mod(gpu, &x, seq, &head_mod[1], &head_mod[0])?;
        gpu.free(x);
        let out = self.linear_mat(gpu, &y, seq, "head.head.weight", Some("head.head.bias"), DIM, PATCH_FEATS)?;
        gpu.free(y);
        let tokens_out = gpu.download_f32(&out, seq * PATCH_FEATS)?;
        gpu.free(out);
        Ok(unpatchify(&tokens_out, frames, height, width))
    }

    /// One transformer block. Consumes the residual stream and returns the updated one.
    fn block(&self, gpu: &Gpu, x: Buf, b: usize, e0: &[f32], c: &Buf, (seq, cos, sin): (usize, &Buf, &Buf)) -> Result<Buf> {
        let p = format!("blocks.{b}.");
        let ops = &self.ops;
        let m = self.modulation_block(&format!("{p}modulation"), e0)?;
        let (sh1, sc1, g1, sh2, sc2, g2) = (&m[0], &m[1], &m[2], &m[3], &m[4], &m[5]);

        // Self-attention with RMS norms over the full width, then rotary embedding.
        let y = self.ln_mod(gpu, &x, seq, sc1, sh1)?;
        let q = self.linear_mat(gpu, &y, seq, &format!("{p}self_attn.q.weight"), Some(&format!("{p}self_attn.q.bias")), DIM, DIM)?;
        let k = self.linear_mat(gpu, &y, seq, &format!("{p}self_attn.k.weight"), Some(&format!("{p}self_attn.k.bias")), DIM, DIM)?;
        let v = self.linear_mat(gpu, &y, seq, &format!("{p}self_attn.v.weight"), Some(&format!("{p}self_attn.v.bias")), DIM, DIM)?;
        gpu.free(y);
        let qn = self.rms(gpu, &q, seq, &format!("{p}self_attn.norm_q.weight"))?;
        let kn = self.rms(gpu, &k, seq, &format!("{p}self_attn.norm_k.weight"))?;
        gpu.free(q);
        gpu.free(k);
        ops.rope_table(gpu, &qn, cos, sin, (seq, HEADS, HD))?;
        ops.rope_table(gpu, &kn, cos, sin, (seq, HEADS, HD))?;
        let attn = ops.attention_valid(gpu, &qn, &kn, &v, (seq, HEADS, HEADS, HD), false, seq)?;
        gpu.free(qn);
        gpu.free(kn);
        gpu.free(v);
        let o = self.linear_mat(gpu, &attn, seq, &format!("{p}self_attn.o.weight"), Some(&format!("{p}self_attn.o.bias")), DIM, DIM)?;
        gpu.free(attn);
        self.gated_add(gpu, &x, g1, &o, seq)?;
        gpu.free(o);

        // Cross-attention to the text: the affine norm3, then queries from x and keys and values
        // from the context, all 512 text rows with no mask.
        let n3w = self.small_vec(&format!("{p}norm3.weight"))?;
        let n3b = self.small_vec(&format!("{p}norm3.bias"))?;
        let scale3: Vec<f32> = n3w.iter().map(|w| w - 1.0).collect();
        let y = self.ln_mod(gpu, &x, seq, &scale3, n3b)?;
        let cq = self.linear_mat(gpu, &y, seq, &format!("{p}cross_attn.q.weight"), Some(&format!("{p}cross_attn.q.bias")), DIM, DIM)?;
        gpu.free(y);
        let ck = self.linear_mat(gpu, c, TEXT_TOKENS, &format!("{p}cross_attn.k.weight"), Some(&format!("{p}cross_attn.k.bias")), DIM, DIM)?;
        let cv = self.linear_mat(gpu, c, TEXT_TOKENS, &format!("{p}cross_attn.v.weight"), Some(&format!("{p}cross_attn.v.bias")), DIM, DIM)?;
        let cqn = self.rms(gpu, &cq, seq, &format!("{p}cross_attn.norm_q.weight"))?;
        let ckn = self.rms(gpu, &ck, TEXT_TOKENS, &format!("{p}cross_attn.norm_k.weight"))?;
        gpu.free(cq);
        gpu.free(ck);
        let attn = ops.attention_valid(gpu, &cqn, &ckn, &cv, (seq, HEADS, HEADS, HD), false, TEXT_TOKENS)?;
        gpu.free(cqn);
        gpu.free(ckn);
        gpu.free(cv);
        let co = self.linear_mat(gpu, &attn, seq, &format!("{p}cross_attn.o.weight"), Some(&format!("{p}cross_attn.o.bias")), DIM, DIM)?;
        gpu.free(attn);
        ops.add_assign(gpu, &x, &co, seq * DIM)?;
        gpu.free(co);

        // Feed-forward: GELU (tanh) between two linear layers, gated residual.
        let y = self.ln_mod(gpu, &x, seq, sc2, sh2)?;
        let f = self.linear_mat(gpu, &y, seq, &format!("{p}ffn.0.weight"), Some(&format!("{p}ffn.0.bias")), DIM, FFN)?;
        gpu.free(y);
        self.gelu_in_place(gpu, &f, seq * FFN)?;
        let f2 = self.linear_mat(gpu, &f, seq, &format!("{p}ffn.2.weight"), Some(&format!("{p}ffn.2.bias")), FFN, DIM)?;
        gpu.free(f);
        self.gated_add(gpu, &x, g2, &f2, seq)?;
        gpu.free(f2);
        Ok(x)
    }

    /// LayerNorm (no affine) of `x`, then `* (1 + scale) + shift`, with per-feature vectors.
    fn ln_mod(&self, gpu: &Gpu, x: &Buf, rows: usize, scale: &[f32], shift: &[f32]) -> Result<Buf> {
        let sc = gpu.upload_f32(scale)?;
        let sh = gpu.upload_f32(shift)?;
        let y = self.ops.ln_modulate(gpu, x, rows, DIM, &sc, &sh, EPS)?;
        gpu.free(sc);
        gpu.free(sh);
        Ok(y)
    }

    /// RMS norm over the full width of `rows` rows, with the named f32 weight.
    fn rms(&self, gpu: &Gpu, x: &Buf, rows: usize, name: &str) -> Result<Buf> {
        let w = gpu.upload_f32(self.small_vec(name)?)?;
        let y = self.ops.rmsnorm(gpu, x, rows, DIM, &w, EPS)?;
        gpu.free(w);
        Ok(y)
    }

    /// `x` (rows x inp) times the named bf16 matrix `[out][inp]`, plus an optional bias.
    #[allow(clippy::too_many_arguments)]
    fn linear_mat(
        &self,
        gpu: &Gpu,
        x: &Buf,
        rows: usize,
        weight: &str,
        bias: Option<&str>,
        inp: usize,
        out: usize,
    ) -> Result<Buf> {
        let w = self.mats.get(weight).ok_or_else(|| Error::Model(format!("no weight {weight}")))?;
        let y = self.ops.gemm(gpu, x, rows, w, out, inp)?;
        if let Some(name) = bias {
            let b = gpu.upload_f32(self.small_vec(name)?)?;
            gpu.dispatch(&self.bias_add, &[&y, &b], &words(&[(rows * out) as u32, out as u32]), [(rows * out).div_ceil(256) as u32, 1, 1])?;
            gpu.free(b);
        }
        Ok(y)
    }

    fn gelu_in_place(&self, gpu: &Gpu, x: &Buf, n: usize) -> Result<()> {
        gpu.dispatch(&self.gelu, &[x], &(n as u32).to_le_bytes(), [n.div_ceil(256) as u32, 1, 1])
    }

    /// `x += gate * y`, with the per-feature gate uploaded for this call.
    fn gated_add(&self, gpu: &Gpu, x: &Buf, gate: &[f32], y: &Buf, rows: usize) -> Result<()> {
        let g = gpu.upload_f32(gate)?;
        let r = self.ops.gated_add(gpu, x, &g, y, rows, DIM);
        gpu.free(g);
        r
    }

    fn small_vec(&self, name: &str) -> Result<&Vec<f32>> {
        self.small.get(name).ok_or_else(|| Error::Model(format!("no tensor {name}")))
    }

    /// Host matrix-vector product with a small f32 weight `[out][inp]` and optional bias.
    fn matvec_small(&self, weight: &str, bias: Option<&str>, x: &[f32]) -> Result<Vec<f32>> {
        let shape = self.shapes.get(weight).ok_or_else(|| Error::Model(format!("no tensor {weight}")))?;
        let (out, inp) = (shape[0], shape[1]);
        let w = self.small_vec(weight)?;
        let mut y = vec![0.0f32; out];
        for (o, yo) in y.iter_mut().enumerate() {
            let row = &w[o * inp..(o + 1) * inp];
            *yo = row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
        }
        if let Some(name) = bias {
            for (yo, bo) in y.iter_mut().zip(self.small_vec(name)?) {
                *yo += bo;
            }
        }
        Ok(y)
    }

    /// The time embedding: sinusoid of `t`, linear, SiLU, linear.
    fn time_embedding(&self, t: f32) -> Result<Vec<f32>> {
        let half = FREQ_DIM / 2;
        let mut s = Vec::with_capacity(FREQ_DIM);
        let freqs: Vec<f64> = (0..half).map(|k| (-(10000.0f64).ln() * k as f64 / half as f64).exp()).collect();
        for f in &freqs {
            s.push(((t as f64) * f).cos() as f32);
        }
        for f in &freqs {
            s.push(((t as f64) * f).sin() as f32);
        }
        let h = self.matvec_small("time_embedding.0.weight", Some("time_embedding.0.bias"), &s)?;
        self.matvec_small("time_embedding.2.weight", Some("time_embedding.2.bias"), &silu(&h))
    }

    /// The six modulation vectors of a block: its `modulation` row plus `e0` rows.
    fn modulation_block(&self, name: &str, e0: &[f32]) -> Result<Vec<Vec<f32>>> {
        let m = self.small_vec(name)?;
        Ok((0..6).map(|i| (0..DIM).map(|d| m[i * DIM + d] + e0[i * DIM + d]).collect()).collect())
    }

    /// `count` modulation rows of a `[1, count, DIM]` tensor, each plus the time embedding `e`.
    fn modulation_rows(&self, name: &str, e: &[f32], count: usize) -> Result<Vec<Vec<f32>>> {
        let m = self.small_vec(name)?;
        Ok((0..count).map(|i| (0..DIM).map(|d| m[i * DIM + d] + e[d]).collect()).collect())
    }
}

fn silu(v: &[f32]) -> Vec<f32> {
    v.iter().map(|x| x / (1.0 + (-x).exp())).collect()
}

fn words(xs: &[u32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f32_values(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

/// Rounds f32 values to bf16 (round to nearest even), two little-endian bytes each.
fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for v in values {
        let bits = v.to_bits();
        let rounded = ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16;
        out.extend_from_slice(&rounded.to_le_bytes());
    }
    out
}

/// Tokens `[seq][64]` from the latent `[16][F][H][W]`: feature `c * 4 + i * 2 + j` of the 2x2 patch.
pub fn patchify(latent: &[f32], frames: usize, height: usize, width: usize) -> Vec<f32> {
    let (ph, pw) = (height / 2, width / 2);
    let mut out = vec![0.0f32; frames * ph * pw * PATCH_FEATS];
    for f in 0..frames {
        for hp in 0..ph {
            for wp in 0..pw {
                let tok = ((f * ph + hp) * pw + wp) * PATCH_FEATS;
                for c in 0..LATENT_CHANNELS {
                    for i in 0..2 {
                        for j in 0..2 {
                            let src = ((c * frames + f) * height + hp * 2 + i) * width + wp * 2 + j;
                            out[tok + c * 4 + i * 2 + j] = latent[src];
                        }
                    }
                }
            }
        }
    }
    out
}

/// Inverse of [`patchify`] for the head's output: feature `(i * 2 + j) * 16 + c` back to `[16][F][H][W]`.
pub fn unpatchify(tokens: &[f32], frames: usize, height: usize, width: usize) -> Vec<f32> {
    let (ph, pw) = (height / 2, width / 2);
    let mut out = vec![0.0f32; LATENT_CHANNELS * frames * height * width];
    for f in 0..frames {
        for hp in 0..ph {
            for wp in 0..pw {
                let tok = ((f * ph + hp) * pw + wp) * PATCH_FEATS;
                for i in 0..2 {
                    for j in 0..2 {
                        for c in 0..LATENT_CHANNELS {
                            let dst = ((c * frames + f) * height + hp * 2 + i) * width + wp * 2 + j;
                            out[dst] = tokens[tok + (i * 2 + j) * LATENT_CHANNELS + c];
                        }
                    }
                }
            }
        }
    }
    out
}

/// Per-token cos and sin `[seq][HD]`, each frequency repeated for its interleaved pair. The 64
/// complex channels are 22 for frames, then 21 for height and 21 for width.
pub fn rope_tables(frames: usize, ph: usize, pw: usize) -> (Vec<f32>, Vec<f32>) {
    let axis = |dim: usize, n: usize| -> Vec<Vec<f64>> {
        let inv: Vec<f64> = (0..dim / 2).map(|j| 1.0 / (10000.0f64).powf(2.0 * j as f64 / dim as f64)).collect();
        (0..n).map(|p| inv.iter().map(|i| p as f64 * i).collect()).collect()
    };
    let (af, ah, aw) = (axis(44, frames), axis(42, ph), axis(42, pw));
    let seq = frames * ph * pw;
    let mut cos = Vec::with_capacity(seq * HD);
    let mut sin = Vec::with_capacity(seq * HD);
    for af_f in &af {
        for ah_h in &ah {
            for aw_w in &aw {
                let angles: Vec<f64> = af_f.iter().chain(ah_h.iter()).chain(aw_w.iter()).copied().collect();
                for a in angles {
                    cos.push(a.cos() as f32);
                    cos.push(a.cos() as f32);
                    sin.push(a.sin() as f32);
                    sin.push(a.sin() as f32);
                }
            }
        }
    }
    (cos, sin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patchify_round_trips_through_the_head_order() {
        // Head output order is the inverse of the input order only after the channel mapping
        // differs; check the input side is a permutation and the output side a round trip of
        // the head layout.
        let (f, h, w) = (2, 4, 6);
        let latent: Vec<f32> = (0..LATENT_CHANNELS * f * h * w).map(|i| i as f32).collect();
        let tok = patchify(&latent, f, h, w);
        let mut sorted_in = latent.clone();
        let mut sorted_tok = tok.clone();
        sorted_in.sort_by(f32::total_cmp);
        sorted_tok.sort_by(f32::total_cmp);
        assert_eq!(sorted_in, sorted_tok);
        // Unpatchify expects the head's feature order: converting the input tokens into that
        // order and back must restore the latent.
        let mut head = vec![0.0f32; tok.len()];
        for t in 0..tok.len() / PATCH_FEATS {
            for c in 0..LATENT_CHANNELS {
                for i in 0..2 {
                    for j in 0..2 {
                        head[t * PATCH_FEATS + (i * 2 + j) * LATENT_CHANNELS + c] = tok[t * PATCH_FEATS + c * 4 + i * 2 + j];
                    }
                }
            }
        }
        assert_eq!(unpatchify(&head, f, h, w), latent);
    }

    #[test]
    fn bf16_rounds_to_nearest() {
        let b = bf16_bytes(&[1.0, -2.5, 1.0045]);
        let v: Vec<f32> = b.chunks_exact(2).map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)).collect();
        assert_eq!(v, vec![1.0, -2.5, 1.0078125]);
    }

    /// Time of one denoising step at a phone-sized clip: 21 latent frames of 80 x 46 (368 x 640
    /// pixels, 81 frames), with the weights already resident. Also reports peak device memory.
    #[test]
    #[ignore = "timing only; needs models/wan2.1-t2v-1.3b; run with --ignored --nocapture"]
    fn phone_clip_step_timing() {
        let dir = Path::new("models/wan2.1-t2v-1.3b");
        let Ok(gpu) = Gpu::open() else { return };
        let dit = Dit::open(&gpu, dir).unwrap();
        let (f, h, w) = (21usize, 80usize, 46usize);
        let latent: Vec<f32> = crate::flux2_pipeline::gaussian_noise(5, LATENT_CHANNELS * f * h * w);
        let context = vec![0.01f32; TEXT_TOKENS * TEXT_DIM];
        let t0 = std::time::Instant::now();
        let out = dit.predict(&gpu, &latent, (f, h, w), 500.0, &context).unwrap();
        let (_, peak) = gpu.device_bytes();
        println!(
            "one step, {} tokens: {:.2} s, peak device memory {:.2} GiB, output {} values",
            f * (h / 2) * (w / 2),
            t0.elapsed().as_secs_f64(),
            peak as f64 / (1u64 << 30) as f64,
            out.len()
        );
        dit.destroy(&gpu);
    }

    /// The transformer matches `tools/refgen/dit_ref.py` on a 2 x 8 x 8 latent at t = 500.
    /// Needs the model folder, the reference files, and a GPU.
    #[test]
    #[ignore = "needs models/wan2.1-t2v-1.3b and its reference; run with --ignored --nocapture"]
    fn matches_reference() {
        let dir = Path::new("models/wan2.1-t2v-1.3b");
        let refs = dir.join("refs").join("dit_small_f2_8x8_t500.safetensors");
        let Ok(gpu) = Gpu::open() else { return };
        let rh = Header::read(&refs).unwrap();
        let read = |name: &str| f32_values(&rh.read_bytes(rh.get(name).unwrap()).unwrap());
        let latent = read("latent");
        let want = read("pred");
        let context = read("context");
        let dit = Dit::open(&gpu, dir).unwrap();
        let got = dit.predict(&gpu, &latent, (2, 8, 8), 500.0, &context).unwrap();
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (g, w) in got.iter().zip(&want) {
            num += ((g - w) as f64).powi(2);
            den += (*w as f64).powi(2);
        }
        let rel = (num / den).sqrt();
        println!("transformer vs PyTorch reference: relative RMS {rel:.5}");
        dit.destroy(&gpu);
        assert!(rel < 0.05, "relative RMS {rel}");
    }
}
