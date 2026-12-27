//! The Wan2.1 VAE decoder on the Vulkan GPU: latents to RGB frames.
//!
//! Mirrors `tools/refgen/wan_vae_ref.py`, which decodes the whole latent sequence at once.
//! Activations are fp32 `[C][T][H][W]` buffers on the device. Every convolution is a direct
//! fp32 kernel, which is correct but slow; a tensor-core version comes after this matches.
//! The attention middle block keeps one score row per query on the device, so its memory
//! grows with (T * H * W)^2 / T and will need chunking at phone resolution.

use std::collections::HashMap;
use std::path::Path;

use crate::error::Result;
use crate::gpu::{Buf, Gpu, Kernel, Ops};
use crate::safetensors::Header;

/// Per-channel latent statistics from `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`, `vae/config.json`.
pub const LATENTS_MEAN: [f32; 16] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517,
    -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
];
pub const LATENTS_STD: [f32; 16] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579,
    1.6382, 1.1253, 2.8251, 1.9160,
];
const CHANNELS: usize = 16;

const CONV3D: &[u8] = include_bytes!("../shaders/conv3d.spv");
const RMS_CHANNEL: &[u8] = include_bytes!("../shaders/rms_channel.spv");
const SILU: &[u8] = include_bytes!("../shaders/silu_inplace.spv");
const UPSAMPLE2: &[u8] = include_bytes!("../shaders/upsample2.spv");
const TIME_INTERLEAVE: &[u8] = include_bytes!("../shaders/time_interleave.spv");
const ATTN_SCORES: &[u8] = include_bytes!("../shaders/attn_scores.spv");
const ATTN_APPLY: &[u8] = include_bytes!("../shaders/attn_apply.spv");

const CHECKPOINT: &str = "Wan2.1_VAE.safetensors";

/// A feature map on the device, laid out `[C][T][H][W]`.
pub struct Feat {
    buf: Buf,
    c: usize,
    t: usize,
    h: usize,
    w: usize,
}

impl Feat {
    fn numel(&self) -> usize {
        self.c * self.t * self.h * self.w
    }
}

/// The decoded video: `rgb` is `[3][frames][height][width]`, clamped to [-1, 1].
pub struct Video {
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    pub rgb: Vec<f32>,
}

pub struct Vae {
    ops: Ops,
    conv3d: Kernel,
    rms: Kernel,
    silu: Kernel,
    up2: Kernel,
    interleave: Kernel,
    scores: Kernel,
    apply: Kernel,
    weights: HashMap<String, Buf>,
    shapes: HashMap<String, Vec<usize>>,
}

fn pack(xs: &[usize]) -> Vec<u8> {
    xs.iter().flat_map(|&v| (v as u32).to_le_bytes()).collect()
}

fn groups(n: usize, local: usize) -> [u32; 3] {
    [n.div_ceil(local) as u32, 1, 1]
}

fn f32_values(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

/// Replaces `slot` with `next` and frees the old feature map.
fn swap(gpu: &Gpu, slot: &mut Feat, next: Feat) {
    let old = std::mem::replace(slot, next);
    gpu.free(old.buf);
}

impl Vae {
    /// Loads every tensor of the VAE checkpoint as fp32 on the device (about 0.5 GB).
    pub fn open(gpu: &Gpu, dir: &Path) -> Result<Vae> {
        let header = Header::read(&dir.join(CHECKPOINT))?;
        let mut weights = HashMap::new();
        let mut shapes = HashMap::new();
        for t in header.tensors() {
            let values = f32_values(&header.read_bytes(t)?);
            weights.insert(t.name.clone(), gpu.upload_f32(&values)?);
            shapes.insert(t.name.clone(), t.shape.clone());
        }
        Ok(Vae {
            ops: Ops::new(gpu)?,
            conv3d: gpu.kernel(CONV3D, 4, 64)?,
            rms: gpu.kernel(RMS_CHANNEL, 3, 8)?,
            silu: gpu.kernel(SILU, 1, 4)?,
            up2: gpu.kernel(UPSAMPLE2, 2, 12)?,
            interleave: gpu.kernel(TIME_INTERLEAVE, 3, 16)?,
            scores: gpu.kernel(ATTN_SCORES, 2, 16)?,
            apply: gpu.kernel(ATTN_APPLY, 3, 12)?,
            weights,
            shapes,
        })
    }

    fn w(&self, name: &str) -> &Buf {
        self.weights.get(name).unwrap_or_else(|| panic!("VAE tensor {name} missing"))
    }

    /// Convolution with zero padding. `pad_t` pads the front of time (causal), `pad_s` the
    /// spatial sides. `tbase`/`tvalid` select `tvalid` frames starting at `tbase`.
    /// Output time = tvalid + pad_t + 1 - kt.
    #[allow(clippy::too_many_arguments)]
    fn conv(
        &self,
        gpu: &Gpu,
        x: &Feat,
        prefix: &str,
        pad_t: usize,
        pad_s: usize,
        tbase: usize,
        tvalid: usize,
    ) -> Result<Feat> {
        let shape = &self.shapes[&format!("{prefix}.weight")];
        let (cout, kt, kh, kw) = if shape.len() == 5 {
            (shape[0], shape[2], shape[3], shape[4])
        } else {
            (shape[0], 1, shape[2], shape[3])
        };
        let tout = tvalid + pad_t + 1 - kt;
        let hout = x.h + 2 * pad_s + 1 - kh;
        let wout = x.w + 2 * pad_s + 1 - kw;
        let total = cout * tout * hout * wout;
        let out = gpu.alloc_f32(total)?;
        let push = pack(&[
            x.c, cout, x.t, x.h, x.w, kt, kh, kw, pad_t, pad_s, tbase, tvalid, tout, hout, wout,
        ]);
        gpu.dispatch(
            &self.conv3d,
            &[&x.buf, self.w(&format!("{prefix}.weight")), self.w(&format!("{prefix}.bias")), &out],
            &push,
            groups(total, 64),
        )?;
        Ok(Feat { buf: out, c: cout, t: tout, h: hout, w: wout })
    }

    /// Causal convolution over all frames of `x`.
    fn causal(&self, gpu: &Gpu, x: &Feat, prefix: &str, pad_s: usize) -> Result<Feat> {
        let shape = &self.shapes[&format!("{prefix}.weight")];
        let kt = if shape.len() == 5 { shape[2] } else { 1 };
        self.conv(gpu, x, prefix, kt - 1, pad_s, 0, x.t)
    }

    /// Channel RMS norm with the per-channel `gamma` (Wan's `RMS_norm`).
    fn rms(&self, gpu: &Gpu, x: &Feat, gamma: &str) -> Result<Feat> {
        let n = x.t * x.h * x.w;
        let out = gpu.alloc_f32(x.numel())?;
        gpu.dispatch(&self.rms, &[&x.buf, self.w(gamma), &out], &pack(&[x.c, n]), groups(n, 64))?;
        Ok(Feat { buf: out, c: x.c, t: x.t, h: x.h, w: x.w })
    }

    /// `x = silu(x)`, in place.
    fn silu(&self, gpu: &Gpu, x: &Feat) -> Result<()> {
        let n = x.numel();
        gpu.dispatch(&self.silu, &[&x.buf], &pack(&[n]), groups(n, 256))
    }

    fn resblock(&self, gpu: &Gpu, x: &Feat, p: &str) -> Result<Feat> {
        let h0 = self.rms(gpu, x, &format!("{p}.residual.0.gamma"))?;
        self.silu(gpu, &h0)?;
        let h1 = self.causal(gpu, &h0, &format!("{p}.residual.2"), 1)?;
        gpu.free(h0.buf);
        let h2 = self.rms(gpu, &h1, &format!("{p}.residual.3.gamma"))?;
        gpu.free(h1.buf);
        self.silu(gpu, &h2)?;
        let h3 = self.causal(gpu, &h2, &format!("{p}.residual.6"), 1)?;
        gpu.free(h2.buf);
        if self.shapes.contains_key(&format!("{p}.shortcut.weight")) {
            let sc = self.causal(gpu, x, &format!("{p}.shortcut"), 0)?;
            self.ops.add_assign(gpu, &h3.buf, &sc.buf, h3.numel())?;
            gpu.free(sc.buf);
        } else {
            self.ops.add_assign(gpu, &h3.buf, &x.buf, h3.numel())?;
        }
        Ok(h3)
    }

    /// Single-head self-attention over the H*W positions of each frame, with a residual.
    fn attention(&self, gpu: &Gpu, x: &Feat, p: &str) -> Result<Feat> {
        let (c, t, n) = (x.c, x.t, x.h * x.w);
        let tn = t * n;
        let y = self.rms(gpu, x, &format!("{p}.norm.gamma"))?;
        let qkv = self.conv(gpu, &y, &format!("{p}.to_qkv"), 0, 0, 0, t)?;
        gpu.free(y.buf);
        let scores = gpu.alloc_f32(t * n * n)?;
        let mut push = pack(&[c, t, n]);
        push.extend_from_slice(&(1.0 / (c as f32).sqrt()).to_le_bytes());
        gpu.dispatch(&self.scores, &[&qkv.buf, &scores], &push, groups(tn, 64))?;
        let o = gpu.alloc_f32(c * tn)?;
        gpu.dispatch(&self.apply, &[&qkv.buf, &scores, &o], &pack(&[c, t, n]), groups(c * tn, 64))?;
        gpu.free(scores);
        gpu.free(qkv.buf);
        let attended = Feat { buf: o, c, t, h: x.h, w: x.w };
        let proj = self.conv(gpu, &attended, &format!("{p}.proj"), 0, 0, 0, t)?;
        gpu.free(attended.buf);
        self.ops.add_assign(gpu, &proj.buf, &x.buf, proj.numel())?;
        Ok(proj)
    }

    /// Nearest 2x spatial upsampling followed by the 3x3 convolution `{prefix}.resample.1`.
    fn up_spatial(&self, gpu: &Gpu, x: &Feat, prefix: &str) -> Result<Feat> {
        let (h, w) = (2 * x.h, 2 * x.w);
        let u = gpu.alloc_f32(x.c * x.t * h * w)?;
        gpu.dispatch(
            &self.up2,
            &[&x.buf, &u],
            &pack(&[x.c * x.t, x.h, x.w]),
            groups(x.c * x.t * h * w, 64),
        )?;
        let up = Feat { buf: u, c: x.c, t: x.t, h, w };
        let y = self.conv(gpu, &up, &format!("{prefix}.resample.1"), 0, 1, 0, x.t)?;
        gpu.free(up.buf);
        Ok(y)
    }

    /// Temporal 2x upsampling. The first frame is kept, and each later frame becomes two.
    fn up_time(&self, gpu: &Gpu, x: Feat, prefix: &str) -> Result<Feat> {
        if x.t == 1 {
            return Ok(x);
        }
        let tn = x.t - 1;
        let rest = self.conv(gpu, &x, &format!("{prefix}.time_conv"), 2, 0, 1, tn)?;
        let total = x.c * (1 + 2 * tn) * x.h * x.w;
        let out = gpu.alloc_f32(total)?;
        let hw = x.h * x.w;
        gpu.dispatch(
            &self.interleave,
            &[&x.buf, &rest.buf, &out],
            &pack(&[x.c, tn, hw, x.t]),
            groups(total, 64),
        )?;
        gpu.free(rest.buf);
        gpu.free(x.buf);
        Ok(Feat { buf: out, c: x.c, t: 1 + 2 * tn, h: x.h, w: x.w })
    }

    /// Decodes a normalised latent `[16][t][h][w]` to video. The output is `[3][F][8h][8w]`
    /// with F = 1 + 4 (t - 1).
    pub fn decode(&self, gpu: &Gpu, latent: &[f32], t: usize, h: usize, w: usize) -> Result<Video> {
        let n = t * h * w;
        let mut z = vec![0f32; CHANNELS * n];
        for ch in 0..CHANNELS {
            for i in 0..n {
                z[ch * n + i] = latent[ch * n + i] * LATENTS_STD[ch] + LATENTS_MEAN[ch];
            }
        }
        let mut x = Feat { buf: gpu.upload_f32(&z)?, c: CHANNELS, t, h, w };

        let next = self.causal(gpu, &x, "conv2", 0)?;
        swap(gpu, &mut x, next);
        let next = self.causal(gpu, &x, "decoder.conv1", 1)?;
        swap(gpu, &mut x, next);
        let next = self.resblock(gpu, &x, "decoder.middle.0")?;
        swap(gpu, &mut x, next);
        let next = self.attention(gpu, &x, "decoder.middle.1")?;
        swap(gpu, &mut x, next);
        let next = self.resblock(gpu, &x, "decoder.middle.2")?;
        swap(gpu, &mut x, next);

        for i in 0..15 {
            let p = format!("decoder.upsamples.{i}");
            match i {
                3 | 7 => {
                    x = self.up_time(gpu, x, &p)?;
                    let next = self.up_spatial(gpu, &x, &p)?;
                    swap(gpu, &mut x, next);
                }
                11 => {
                    let next = self.up_spatial(gpu, &x, &p)?;
                    swap(gpu, &mut x, next);
                }
                _ => {
                    let next = self.resblock(gpu, &x, &p)?;
                    swap(gpu, &mut x, next);
                }
            }
        }

        let g = self.rms(gpu, &x, "decoder.head.0.gamma")?;
        gpu.free(x.buf);
        self.silu(gpu, &g)?;
        let out = self.causal(gpu, &g, "decoder.head.2", 1)?;
        gpu.free(g.buf);

        let mut rgb = gpu.download_f32(&out.buf, out.numel())?;
        for v in rgb.iter_mut() {
            *v = v.clamp(-1.0, 1.0);
        }
        let video = Video { frames: out.t, height: out.h, width: out.w, rgb };
        gpu.free(out.buf);
        Ok(video)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
        let num: f64 = got.iter().zip(want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let den: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
        (num / den).sqrt()
    }

    /// Decodes the 2 x 8 x 8 latent from `tools/refgen/wan_vae_ref.py` (seed 1) and compares.
    #[test]
    #[ignore = "needs models/wan2.1-t2v-1.3b and its VAE reference; run with --ignored --nocapture"]
    fn matches_reference() {
        let dir = Path::new("models/wan2.1-t2v-1.3b");
        let refs = Header::read(&dir.join("refs/vae_small_t2_8x8.safetensors")).unwrap();
        let read = |name: &str| f32_values(&refs.read_bytes(refs.get(name).unwrap()).unwrap());
        let latent = read("latent");
        let want = read("video");

        let gpu = Gpu::open().unwrap();
        let vae = Vae::open(&gpu, dir).unwrap();
        let video = vae.decode(&gpu, &latent, 2, 8, 8).unwrap();
        assert_eq!((video.frames, video.height, video.width), (5, 64, 64));
        let err = rel_rms(&video.rgb, &want);
        println!("VAE decoder vs PyTorch reference: relative RMS {err:.2e}");
        assert!(err < 0.02, "relative RMS {err}");
    }

    /// One decode of a phone-sized latent slice, for timing and device memory.
    /// `cargo test --release vae_decode_timing -- --ignored --nocapture`
    #[test]
    #[ignore = "timing only; needs models/wan2.1-t2v-1.3b; run with --ignored --nocapture"]
    fn vae_decode_timing() {
        let dir = Path::new("models/wan2.1-t2v-1.3b");
        let gpu = Gpu::open().unwrap();
        let vae = Vae::open(&gpu, dir).unwrap();
        let (t, h, w) = (3usize, 24usize, 40usize);
        let latent: Vec<f32> = (0..CHANNELS * t * h * w).map(|i| ((i % 97) as f32 - 48.0) / 40.0).collect();
        let start = std::time::Instant::now();
        let video = vae.decode(&gpu, &latent, t, h, w).unwrap();
        let secs = start.elapsed().as_secs_f64();
        let (peak, _) = gpu.device_bytes();
        println!(
            "decode {t}x{h}x{w} latent -> {}x{}x{} video: {secs:.2} s, device {:.2} GiB",
            video.frames,
            video.height,
            video.width,
            peak as f64 / (1u64 << 30) as f64
        );
    }
}
