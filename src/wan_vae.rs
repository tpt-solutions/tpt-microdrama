//! The Wan2.1 VAE decoder on the Vulkan GPU: latents to RGB frames.
//!
//! Mirrors `tools/refgen/wan_vae_ref.py`, but decodes the way Wan's own decoder does: one latent
//! frame at a time. Each causal 3D convolution keeps the last two input frames, and each temporal
//! upsample keeps the same kind of state, so the whole clip never has to be resident. Feature maps
//! are pixel-major `[frame][y][x][channel]` fp32 buffers. Convolutions run as an implicit GEMM on
//! tensor cores (f16 products, f32 accumulation).
//!
//! The streamed output matches the full-sequence reference up to the f16 rounding of the
//! convolution inputs.

use std::collections::{HashMap, HashSet};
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

const CONV: &[u8] = include_bytes!("../shaders/conv3d_coopmat.spv");
const RMS: &[u8] = include_bytes!("../shaders/rms_pix.spv");
const SILU: &[u8] = include_bytes!("../shaders/silu_inplace.spv");
const UPSAMPLE2: &[u8] = include_bytes!("../shaders/upsample2_pix.spv");
const INTERLEAVE: &[u8] = include_bytes!("../shaders/interleave_pix.spv");
const CACHE_UPDATE: &[u8] = include_bytes!("../shaders/cache_update.spv");
const GEMM: &[u8] = include_bytes!("../shaders/gemm_tc.spv");
const SOFTMAX_ROWS: &[u8] = include_bytes!("../shaders/attn_softmax_rows.spv");

const CHECKPOINT: &str = "Wan2.1_VAE.safetensors";

/// A pixel-major feature map on the device: `[t][h][w][c]`.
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

/// Per-stream state: the causal caches (two frames per convolution) and which temporal
/// upsamples have already seen their first frame.
#[derive(Default)]
struct Stream {
    caches: HashMap<String, Buf>,
    seen: HashSet<String>,
}

impl Stream {
    /// Takes the cache for `name`, or a zeroed one of `len` values if none exists yet.
    fn take(&mut self, gpu: &Gpu, name: &str, len: usize) -> Result<Buf> {
        match self.caches.remove(name) {
            Some(buf) => Ok(buf),
            None => gpu.upload_f32(&vec![0.0; len]),
        }
    }

    fn put(&mut self, name: &str, buf: Buf) {
        self.caches.insert(name.to_string(), buf);
    }

    /// True the first time `name` is seen.
    fn first(&mut self, name: &str) -> bool {
        self.seen.insert(name.to_string())
    }

    fn finish(self, gpu: &Gpu) {
        for (_, buf) in self.caches {
            gpu.free(buf);
        }
    }
}

pub struct Vae {
    ops: Ops,
    conv: Kernel,
    rms: Kernel,
    silu: Kernel,
    up2: Kernel,
    interleave: Kernel,
    gemm: Kernel,
    softmax_rows: Kernel,
    cache_update: Kernel,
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
            // The encoder's tensors are not used by the decoder.
            if !(t.name.starts_with("decoder.") || t.name.starts_with("conv2.")) {
                continue;
            }
            let mut values = f32_values(&header.read_bytes(t)?);
            if t.name.ends_with(".weight") && t.shape.len() >= 4 {
                // Convolution weights: [cout][cin][taps] -> [cout][taps][cin], so the kernel reads
                // input channels as vec4s.
                let (cout, cin) = (t.shape[0], t.shape[1]);
                let taps: usize = t.shape[2..].iter().product();
                assert_eq!(cin % 4, 0, "{} has cin {cin}", t.name);
                let mut packed = vec![0f32; values.len()];
                for co in 0..cout {
                    for ci in 0..cin {
                        for tap in 0..taps {
                            packed[(co * taps + tap) * cin + ci] = values[(co * cin + ci) * taps + tap];
                        }
                    }
                }
                values = packed;
            }
            weights.insert(t.name.clone(), gpu.upload_f32(&values)?);
            shapes.insert(t.name.clone(), t.shape.clone());
        }
        Ok(Vae {
            ops: Ops::new(gpu)?,
            conv: gpu.kernel(CONV, 5, 64)?,
            rms: gpu.kernel(RMS, 3, 8)?,
            silu: gpu.kernel(SILU, 1, 4)?,
            up2: gpu.kernel(UPSAMPLE2, 2, 16)?,
            interleave: gpu.kernel(INTERLEAVE, 2, 12)?,
            gemm: gpu.kernel(GEMM, 3, 48)?,
            softmax_rows: gpu.kernel(SOFTMAX_ROWS, 1, 4)?,
            cache_update: gpu.kernel(CACHE_UPDATE, 3, 8)?,
            weights,
            shapes,
        })
    }

    fn w(&self, name: &str) -> &Buf {
        self.weights.get(name).unwrap_or_else(|| panic!("VAE tensor {name} missing"))
    }

    /// A 3D convolution over `x` with the causal state of `prefix`. A kernel with time taps
    /// (kt = 3) reads its two cached frames first and then updates the cache; a 1x1x1 kernel
    /// keeps no state. Output frames equal input frames.
    fn conv_stream(&self, gpu: &Gpu, st: &mut Stream, x: &Feat, prefix: &str, pad_s: usize) -> Result<Feat> {
        let shape = &self.shapes[&format!("{prefix}.weight")];
        let (cout, kt, kh, kw) = if shape.len() == 5 {
            (shape[0], shape[2], shape[3], shape[4])
        } else {
            (shape[0], 1, shape[2], shape[3])
        };
        let (hout, wout) = (x.h + 2 * pad_s + 1 - kh, x.w + 2 * pad_s + 1 - kw);
        let hwc = x.h * x.w * x.c;
        let nprev = kt - 1;
        let positions = x.t * hout * wout;
        let cache = if nprev > 0 { Some(st.take(gpu, prefix, 2 * hwc)?) } else { None };
        let out = gpu.alloc_f32(positions * cout)?;
        let prev = cache.as_ref().unwrap_or(&x.buf);
        let push = pack(&[x.c, cout, kt, kh, kw, pad_s, nprev, x.t, x.h, x.w, hout, wout]);
        gpu.dispatch(
            &self.conv,
            &[prev, &x.buf, self.w(&format!("{prefix}.weight")), self.w(&format!("{prefix}.bias")), &out],
            &push,
            [cout.div_ceil(128) as u32, positions.div_ceil(128) as u32, 1],
        )?;
        if let Some(old) = cache {
            let new = gpu.alloc_f32(2 * hwc)?;
            gpu.dispatch(&self.cache_update, &[&old, &x.buf, &new], &pack(&[hwc, x.t]), groups(2 * hwc, 64))?;
            gpu.free(old);
            st.put(prefix, new);
        }
        Ok(Feat { buf: out, c: cout, t: x.t, h: hout, w: wout })
    }

    /// Channel RMS norm with the per-channel `gamma`.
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

    fn resblock(&self, gpu: &Gpu, st: &mut Stream, x: &Feat, p: &str) -> Result<Feat> {
        let mut h = self.rms(gpu, x, &format!("{p}.residual.0.gamma"))?;
        self.silu(gpu, &h)?;
        let next = self.conv_stream(gpu, st, &h, &format!("{p}.residual.2"), 1)?;
        swap(gpu, &mut h, next);
        let next = self.rms(gpu, &h, &format!("{p}.residual.3.gamma"))?;
        swap(gpu, &mut h, next);
        self.silu(gpu, &h)?;
        let out = self.conv_stream(gpu, st, &h, &format!("{p}.residual.6"), 1)?;
        gpu.free(h.buf);
        if self.shapes.contains_key(&format!("{p}.shortcut.weight")) {
            let sc = self.conv_stream(gpu, st, x, &format!("{p}.shortcut"), 0)?;
            self.ops.add_assign(gpu, &out.buf, &sc.buf, out.numel())?;
            gpu.free(sc.buf);
        } else {
            self.ops.add_assign(gpu, &out.buf, &x.buf, out.numel())?;
        }
        Ok(out)
    }

    /// Single-head self-attention over the H*W positions of one frame, with a residual.
    /// Both products run on tensor cores through `gemm_tc`; only the row softmax is separate.
    fn attention(&self, gpu: &Gpu, st: &mut Stream, x: &Feat, p: &str) -> Result<Feat> {
        assert_eq!(x.t, 1, "attention runs on single frames");
        let (c, n) = (x.c, x.h * x.w);
        let y = self.rms(gpu, x, &format!("{p}.norm.gamma"))?;
        let qkv = self.conv_stream(gpu, st, &y, &format!("{p}.to_qkv"), 0)?;
        gpu.free(y.buf);
        // qkv is [N][3C]: q at column 0, k at C, v at 2C.
        // scores[i][j] = q_i . k_j / sqrt(C)
        let scores = gpu.alloc_f32(n * n)?;
        self.gemm(gpu, &qkv.buf, &qkv.buf, &scores, (n, n, c), (0, 3 * c, 1, c, 1, 3 * c), 1.0 / (c as f32).sqrt())?;
        gpu.dispatch(&self.softmax_rows, &[&scores], &pack(&[n]), groups(n, 64))?;
        // attended[i][ch] = sum_j P[i][j] * v_j[ch]
        let o = gpu.alloc_f32(n * c)?;
        self.gemm(gpu, &scores, &qkv.buf, &o, (n, c, n), (0, n, 1, 2 * c, 3 * c, 1), 1.0)?;
        gpu.free(scores);
        gpu.free(qkv.buf);
        let attended = Feat { buf: o, c, t: 1, h: x.h, w: x.w };
        let proj = self.conv_stream(gpu, st, &attended, &format!("{p}.proj"), 0)?;
        gpu.free(attended.buf);
        self.ops.add_assign(gpu, &proj.buf, &x.buf, proj.numel())?;
        Ok(proj)
    }

    /// `c[m][n] = alpha * sum_k a(m, k) * b(k, n)` on tensor cores. `dims` is (m, n, k);
    /// `a` is (row stride, k stride, column offset of k in `a`'s row) packed as
    /// `(a_off, a_rs, a_ks)`, and `b` is (b_off, b_ks, b_ns) as in `gemm_tc.comp`.
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        gpu: &Gpu,
        a: &Buf,
        b: &Buf,
        out: &Buf,
        (m, n, k): (usize, usize, usize),
        (a_off, a_rs, a_ks, b_off, b_ks, b_ns): (usize, usize, usize, usize, usize, usize),
        alpha: f32,
    ) -> Result<()> {
        let mut push = pack(&[m, n, k, a_off, a_rs, a_ks, b_off, b_ks, b_ns, n]);
        push.extend_from_slice(&alpha.to_le_bytes());
        gpu.dispatch(&self.gemm, &[a, b, out], &push, [n.div_ceil(128) as u32, m.div_ceil(128) as u32, 1])
    }

    /// Nearest 2x spatial upsampling followed by the 3x3 convolution `{prefix}.resample.1`.
    fn up_spatial(&self, gpu: &Gpu, st: &mut Stream, x: &Feat, prefix: &str) -> Result<Feat> {
        let (h, w) = (2 * x.h, 2 * x.w);
        let total = x.t * h * w * x.c;
        let u = gpu.alloc_f32(total)?;
        gpu.dispatch(&self.up2, &[&x.buf, &u], &pack(&[x.t, x.h, x.w, x.c]), groups(total, 64))?;
        let up = Feat { buf: u, c: x.c, t: x.t, h, w };
        let y = self.conv_stream(gpu, st, &up, &format!("{prefix}.resample.1"), 1)?;
        gpu.free(up.buf);
        Ok(y)
    }

    /// Temporal 2x upsampling. The stream's first frame passes through as a single frame; every
    /// later frame becomes two.
    fn up_time(&self, gpu: &Gpu, st: &mut Stream, x: Feat, prefix: &str) -> Result<Feat> {
        if st.first(prefix) {
            return Ok(x);
        }
        let rest = self.conv_stream(gpu, st, &x, &format!("{prefix}.time_conv"), 0)?;
        let (m, hw, c) = (x.t, x.h * x.w, x.c);
        let total = 2 * m * hw * c;
        let out = gpu.alloc_f32(total)?;
        gpu.dispatch(&self.interleave, &[&rest.buf, &out], &pack(&[m, hw, c]), groups(total, 64))?;
        gpu.free(rest.buf);
        gpu.free(x.buf);
        Ok(Feat { buf: out, c, t: 2 * m, h: x.h, w: x.w })
    }

    /// Decodes one latent frame through the stream, returning RGB `[t][8h][8w][3]`.
    fn stream_frame(&self, gpu: &Gpu, st: &mut Stream, input: Feat) -> Result<Feat> {
        let mut x = self.conv_stream(gpu, st, &input, "conv2", 0)?;
        gpu.free(input.buf);
        let next = self.conv_stream(gpu, st, &x, "decoder.conv1", 1)?;
        swap(gpu, &mut x, next);
        let next = self.resblock(gpu, st, &x, "decoder.middle.0")?;
        swap(gpu, &mut x, next);
        let next = self.attention(gpu, st, &x, "decoder.middle.1")?;
        swap(gpu, &mut x, next);
        let next = self.resblock(gpu, st, &x, "decoder.middle.2")?;
        swap(gpu, &mut x, next);

        for i in 0..15 {
            let p = format!("decoder.upsamples.{i}");
            match i {
                3 | 7 => {
                    x = self.up_time(gpu, st, x, &p)?;
                    let next = self.up_spatial(gpu, st, &x, &p)?;
                    swap(gpu, &mut x, next);
                }
                11 => {
                    let next = self.up_spatial(gpu, st, &x, &p)?;
                    swap(gpu, &mut x, next);
                }
                _ => {
                    let next = self.resblock(gpu, st, &x, &p)?;
                    swap(gpu, &mut x, next);
                }
            }
        }

        let g = self.rms(gpu, &x, "decoder.head.0.gamma")?;
        swap(gpu, &mut x, g);
        self.silu(gpu, &x)?;
        let out = self.conv_stream(gpu, st, &x, "decoder.head.2", 1)?;
        gpu.free(x.buf);
        Ok(out)
    }

    /// Frees the weights, the kernels and the operations.
    pub fn destroy(self, gpu: &Gpu) {
        for (_, buf) in self.weights {
            gpu.free(buf);
        }
        self.conv.destroy(gpu);
        self.rms.destroy(gpu);
        self.silu.destroy(gpu);
        self.up2.destroy(gpu);
        self.interleave.destroy(gpu);
        self.gemm.destroy(gpu);
        self.softmax_rows.destroy(gpu);
        self.cache_update.destroy(gpu);
        self.ops.destroy(gpu);
    }

    /// Decodes a normalised latent `[16][t][h][w]` to video, one latent frame at a time. The
    /// output is `[3][F][8h][8w]` with F = 1 + 4 (t - 1).
    pub fn decode(&self, gpu: &Gpu, latent: &[f32], t: usize, h: usize, w: usize) -> Result<Video> {
        let (hw, n) = (h * w, t * h * w);
        let frames = 1 + 4 * (t - 1);
        let (oh, ow) = (8 * h, 8 * w);
        let plane = oh * ow;
        let mut rgb = vec![0f32; 3 * frames * plane];
        let mut st = Stream::default();
        let mut written = 0usize;
        for k in 0..t {
            let mut z = vec![0f32; hw * CHANNELS];
            for pos in 0..hw {
                for ch in 0..CHANNELS {
                    z[pos * CHANNELS + ch] = latent[ch * n + k * hw + pos] * LATENTS_STD[ch] + LATENTS_MEAN[ch];
                }
            }
            let input = Feat { buf: gpu.upload_f32(&z)?, c: CHANNELS, t: 1, h, w };
            let out = self.stream_frame(gpu, &mut st, input)?;
            let pixels = gpu.download_f32(&out.buf, out.numel())?;
            for f in 0..out.t {
                for p in 0..plane {
                    for ch in 0..3 {
                        let v = pixels[(f * plane + p) * 3 + ch].clamp(-1.0, 1.0);
                        rgb[(ch * frames + written + f) * plane + p] = v;
                    }
                }
            }
            written += out.t;
            gpu.free(out.buf);
        }
        assert_eq!(written, frames);
        st.finish(gpu);
        Ok(Video { frames, height: oh, width: ow, rgb })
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

    /// Decodes a phone-sized latent (21 x 80 x 46 gives 81 x 640 x 368 video), for timing and
    /// device memory. `cargo test --release vae_decode_phone -- --ignored --nocapture`
    #[test]
    #[ignore = "timing only; needs models/wan2.1-t2v-1.3b; run with --ignored --nocapture"]
    fn vae_decode_phone() {
        let dir = Path::new("models/wan2.1-t2v-1.3b");
        let gpu = Gpu::open().unwrap();
        let vae = Vae::open(&gpu, dir).unwrap();
        let (t, h, w) = (21usize, 80usize, 46usize);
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
