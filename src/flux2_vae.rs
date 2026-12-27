//! The FLUX.2 VAE decoder on the Vulkan GPU.
//!
//! Mirrors the decode path of diffusers' `AutoencoderKLFlux2`: the pipeline's
//! batch-norm denormalisation and unpatchify (done on the host, see
//! [`latents_from_packed`]), then `post_quant_conv`, the decoder (conv_in, mid
//! block with one attention head, three upsampling stages, output head).
//!
//! Activations are pixel-major `[H*W, C]`. Weights stay bf16 on the device; the
//! convolution shader widens them as it reads. Convolutions are direct, not
//! im2col, which is simple and exact but not yet fast (see todo.md).

use crate::error::{Error, Result};
use crate::gpu::{Buf, Gpu, Kernel, Ops};
use crate::safetensors::{Dtype, Header, TensorInfo};

const CONV: &[u8] = include_bytes!("../shaders/conv_pm.spv");
const GROUPNORM: &[u8] = include_bytes!("../shaders/groupnorm_pm.spv");
const UPSAMPLE: &[u8] = include_bytes!("../shaders/upsample_pm.spv");

/// Packed latent channels from the transformer (before unpatchify).
pub const PACKED_CHANNELS: usize = 128;
/// Decoder input channels (after unpatchify).
pub const LATENT_CHANNELS: usize = 32;
/// Spatial factor of the decoder: three 2x upsampling stages.
pub const SCALE: usize = 8;
/// GroupNorm settings of the VAE: `norm_num_groups` 32 in `vae/config.json`, and diffusers' default eps.
const GROUPS: usize = 32;
const NORM_EPS: f32 = 1e-6;
/// `batch_norm_eps` in `vae/config.json`.
const BN_EPS: f32 = 1e-4;

/// A convolution (k = 3 or 1) or a linear layer (stored as `[out, in]`, k = 1).
struct Conv {
    w: Buf,
    b: Buf,
    cin: usize,
    cout: usize,
    k: usize,
}

struct Norm {
    g: Buf,
    b: Buf,
}

struct Resnet {
    n1: Norm,
    c1: Conv,
    n2: Norm,
    c2: Conv,
    short: Option<Conv>,
}

struct Attn {
    norm: Norm,
    q: Conv,
    k: Conv,
    v: Conv,
    o: Conv,
}

struct UpBlock {
    resnets: Vec<Resnet>,
    up: Option<Conv>,
}

/// The VAE decoder with its weights on the device.
pub struct Decoder {
    ops: Ops,
    conv: Kernel,
    norm: Kernel,
    upsample: Kernel,
    post_quant: Conv,
    conv_in: Conv,
    mid: (Resnet, Attn, Resnet),
    blocks: Vec<UpBlock>,
    norm_out: Norm,
    conv_out: Conv,
}

impl Decoder {
    /// Loads the decoder from the VAE's safetensors header. Every tensor is read
    /// and uploaded once, as bf16 (or f32 for the small norm vectors and biases).
    pub fn load(gpu: &Gpu, h: &Header) -> Result<Decoder> {
        let mut blocks = Vec::new();
        for i in 0..4 {
            let base = format!("decoder.up_blocks.{i}");
            let mut resnets = Vec::new();
            for j in 0..3 {
                resnets.push(load_resnet(gpu, h, &format!("{base}.resnets.{j}"))?);
            }
            let up = if h.get(&format!("{base}.upsamplers.0.conv.weight")).is_some() {
                Some(load_conv(gpu, h, &format!("{base}.upsamplers.0.conv"))?)
            } else {
                None
            };
            blocks.push(UpBlock { resnets, up });
        }
        Ok(Decoder {
            ops: Ops::new(gpu)?,
            conv: gpu.kernel(CONV, 4, 20)?,
            norm: gpu.kernel(GROUPNORM, 4, 20)?,
            upsample: gpu.kernel(UPSAMPLE, 2, 12)?,
            post_quant: load_conv(gpu, h, "post_quant_conv")?,
            conv_in: load_conv(gpu, h, "decoder.conv_in")?,
            mid: (
                load_resnet(gpu, h, "decoder.mid_block.resnets.0")?,
                load_attn(gpu, h, "decoder.mid_block.attentions.0")?,
                load_resnet(gpu, h, "decoder.mid_block.resnets.1")?,
            ),
            blocks,
            norm_out: load_norm(gpu, h, "decoder.conv_norm_out")?,
            conv_out: load_conv(gpu, h, "decoder.conv_out")?,
        })
    }

    /// Decodes one latent `[32][h][w]` (CHW, after [`latents_from_packed`]) to an
    /// RGB image `[3][h*8][w*8]` (CHW), in the decoder's output range (about -1 to 1).
    pub fn decode(&self, gpu: &Gpu, latents: &[f32], h: usize, w: usize) -> Result<Vec<f32>> {
        let c_in = LATENT_CHANNELS;
        if latents.len() != c_in * h * w {
            return Err(Error::Model(format!("latents have {} values, expected {}", latents.len(), c_in * h * w)));
        }
        let hw = h * w;
        let mut pm = vec![0f32; hw * c_in];
        for c in 0..c_in {
            for p in 0..hw {
                pm[p * c_in + c] = latents[c * hw + p];
            }
        }

        let x = gpu.upload_f32(&pm)?;
        let mut cur = self.conv(gpu, &x, (h, w), &self.post_quant)?;
        gpu.free(x);
        let next = self.conv(gpu, &cur, (h, w), &self.conv_in)?;
        replace(gpu, &mut cur, next);

        let next = self.resnet(gpu, &cur, (h, w), &self.mid.0)?;
        replace(gpu, &mut cur, next);
        let next = self.attn(gpu, &cur, (h, w), &self.mid.1)?;
        replace(gpu, &mut cur, next);
        let next = self.resnet(gpu, &cur, (h, w), &self.mid.2)?;
        replace(gpu, &mut cur, next);

        let (mut gh, mut gw) = (h, w);
        for block in &self.blocks {
            for r in &block.resnets {
                let next = self.resnet(gpu, &cur, (gh, gw), r)?;
                replace(gpu, &mut cur, next);
            }
            if let Some(up) = &block.up {
                let next = self.upsample(gpu, &cur, (gh, gw), up.cin)?;
                replace(gpu, &mut cur, next);
                gh *= 2;
                gw *= 2;
                let next = self.conv(gpu, &cur, (gh, gw), up)?;
                replace(gpu, &mut cur, next);
            }
        }

        let next = self.norm(gpu, &cur, (gh, gw), &self.norm_out, self.conv_out.cin, true)?;
        gpu.free(cur);
        let out = self.conv(gpu, &next, (gh, gw), &self.conv_out)?;
        gpu.free(next);
        let pm_out = gpu.download_f32(&out, gh * gw * self.conv_out.cout)?;
        gpu.free(out);

        let n = gh * gw;
        let co = self.conv_out.cout;
        let mut chw = vec![0f32; co * n];
        for p in 0..n {
            for c in 0..co {
                chw[c * n + p] = pm_out[p * co + c];
            }
        }
        Ok(chw)
    }

    fn conv(&self, gpu: &Gpu, x: &Buf, (h, w): (usize, usize), c: &Conv) -> Result<Buf> {
        if c.k == 3 {
            if let Some(y) = self.ops.conv3x3(gpu, x, (h, w), (c.cin, c.cout), (&c.w, &c.b))? {
                return Ok(y);
            }
        }
        let y = gpu.alloc_f32(h * w * c.cout)?;
        let push = push_u32(&[h, w, c.cin, c.cout, c.k]);
        gpu.dispatch(&self.conv, &[x, &c.w, &c.b, &y], &push, [groups(h * w, 16), groups(c.cout, 16), 1])?;
        Ok(y)
    }

    fn norm(&self, gpu: &Gpu, x: &Buf, (h, w): (usize, usize), n: &Norm, channels: usize, silu: bool) -> Result<Buf> {
        let y = gpu.alloc_f32(h * w * channels)?;
        let mut push = push_u32(&[h * w, channels, GROUPS]);
        push.extend_from_slice(&NORM_EPS.to_le_bytes());
        push.extend_from_slice(&(silu as u32).to_le_bytes());
        gpu.dispatch(&self.norm, &[x, &n.g, &n.b, &y], &push, [GROUPS as u32, 1, 1])?;
        Ok(y)
    }

    fn upsample(&self, gpu: &Gpu, x: &Buf, (h, w): (usize, usize), c: usize) -> Result<Buf> {
        let y = gpu.alloc_f32(4 * h * w * c)?;
        gpu.dispatch(&self.upsample, &[x, &y], &push_u32(&[h, w, c]), [groups(4 * h * w * c, 256), 1, 1])?;
        Ok(y)
    }

    /// `x + conv2(silu(norm2(conv1(silu(norm1(x))))))`, with a 1x1 shortcut when the channels change.
    fn resnet(&self, gpu: &Gpu, x: &Buf, grid: (usize, usize), r: &Resnet) -> Result<Buf> {
        let (h, w) = grid;
        let cin = r.c1.cin;
        let cout = r.c1.cout;
        let a = self.norm(gpu, x, grid, &r.n1, cin, true)?;
        let b = self.conv(gpu, &a, grid, &r.c1)?;
        gpu.free(a);
        let a = self.norm(gpu, &b, grid, &r.n2, cout, true)?;
        gpu.free(b);
        let b = self.conv(gpu, &a, grid, &r.c2)?;
        gpu.free(a);
        match &r.short {
            Some(s) => {
                let skip = self.conv(gpu, x, grid, s)?;
                self.ops.add_assign(gpu, &b, &skip, h * w * cout)?;
                gpu.free(skip);
            }
            None => self.ops.add_assign(gpu, &b, x, h * w * cout)?,
        }
        Ok(b)
    }

    /// Single-head self-attention over the pixels, with a residual connection.
    fn attn(&self, gpu: &Gpu, x: &Buf, grid: (usize, usize), a: &Attn) -> Result<Buf> {
        let (h, w) = grid;
        let seq = h * w;
        let c = a.q.cin;
        let g = self.norm(gpu, x, grid, &a.norm, c, false)?;
        let q = self.conv(gpu, &g, grid, &a.q)?;
        let k = self.conv(gpu, &g, grid, &a.k)?;
        let v = self.conv(gpu, &g, grid, &a.v)?;
        gpu.free(g);
        let o = self.ops.attention(gpu, &q, &k, &v, (seq, 1, 1, c), false)?;
        gpu.free(q);
        gpu.free(k);
        gpu.free(v);
        let p = self.conv(gpu, &o, grid, &a.o)?;
        gpu.free(o);
        self.ops.add_assign(gpu, &p, x, seq * c)?;
        Ok(p)
    }

    /// Frees every device buffer and kernel the decoder holds.
    pub fn destroy(self, gpu: &Gpu) {
        free_conv(gpu, self.post_quant);
        free_conv(gpu, self.conv_in);
        free_resnet(gpu, self.mid.0);
        free_attn(gpu, self.mid.1);
        free_resnet(gpu, self.mid.2);
        for block in self.blocks {
            for r in block.resnets {
                free_resnet(gpu, r);
            }
            if let Some(up) = block.up {
                free_conv(gpu, up);
            }
        }
        free_norm(gpu, self.norm_out);
        free_conv(gpu, self.conv_out);
        self.conv.destroy(gpu);
        self.norm.destroy(gpu);
        self.upsample.destroy(gpu);
        self.ops.destroy(gpu);
    }
}

/// Packed transformer output `[grid*grid, 128]` (token `h*grid + w`) to the decoder's
/// input `[32][2*grid][2*grid]` (CHW). Matches the pipeline before `vae.decode`:
/// denormalise with the batch-norm running statistics, then unpatchify, where
/// `out[c][2h+i][2w+j] = in[4c + 2i + j][h][w]`.
pub fn latents_from_packed(packed: &[f32], gh: usize, gw: usize, bn_mean: &[f32], bn_var: &[f32]) -> Vec<f32> {
    let n = gh * gw;
    let mut chw = vec![0f32; PACKED_CHANNELS * n];
    for p in 0..n {
        for c in 0..PACKED_CHANNELS {
            let std = (bn_var[c] + BN_EPS).sqrt();
            chw[c * n + p] = packed[p * PACKED_CHANNELS + c] * std + bn_mean[c];
        }
    }
    let (oh, ow) = (2 * gh, 2 * gw);
    let mut out = vec![0f32; LATENT_CHANNELS * oh * ow];
    for c in 0..LATENT_CHANNELS {
        for i in 0..2 {
            for j in 0..2 {
                for h in 0..gh {
                    for w in 0..gw {
                        out[c * oh * ow + (h * 2 + i) * ow + (w * 2 + j)] = chw[(c * 4 + i * 2 + j) * n + h * gw + w];
                    }
                }
            }
        }
    }
    out
}

fn replace(gpu: &Gpu, cur: &mut Buf, next: Buf) {
    let old = std::mem::replace(cur, next);
    gpu.free(old);
}

fn groups(n: usize, local: u32) -> u32 {
    (n as u32).div_ceil(local)
}

fn push_u32(values: &[usize]) -> Vec<u8> {
    values.iter().flat_map(|&v| (v as u32).to_le_bytes()).collect()
}

fn info<'h>(h: &'h Header, name: &str) -> Result<&'h TensorInfo> {
    h.get(name).ok_or_else(|| Error::Model(format!("VAE tensor '{name}' is missing")))
}

/// A bf16 tensor's shape and raw bytes.
fn bf16_raw(h: &Header, name: &str) -> Result<(Vec<usize>, Vec<u8>)> {
    let t = info(h, name)?;
    if t.dtype != Dtype::BF16 {
        return Err(Error::Model(format!("{name} is {:?}, expected BF16", t.dtype)));
    }
    Ok((t.shape.clone(), h.read_bytes(t)?))
}

/// A bf16 tensor widened to f32 on the host.
pub fn f32_values(h: &Header, name: &str) -> Result<Vec<f32>> {
    let (_, bytes) = bf16_raw(h, name)?;
    Ok(bytes
        .chunks_exact(2)
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
        .collect())
}

/// Reorders a 3x3 convolution's raw bf16 weights from `[cout][cin][3][3]` to `[cout][tap][cin]`,
/// so each output channel's K row (taps, then input channels) is contiguous, as in a GEMM.
pub fn repack_conv3x3(raw: &[u8], cout: usize, cin: usize) -> Vec<u8> {
    let mut out = vec![0u8; raw.len()];
    for co in 0..cout {
        for ci in 0..cin {
            for tap in 0..9 {
                let src = ((co * cin + ci) * 9 + tap) * 2;
                let dst = (co * 9 * cin + tap * cin + ci) * 2;
                out[dst..dst + 2].copy_from_slice(&raw[src..src + 2]);
            }
        }
    }
    out
}

fn load_conv(gpu: &Gpu, h: &Header, prefix: &str) -> Result<Conv> {
    let (shape, mut raw) = bf16_raw(h, &format!("{prefix}.weight"))?;
    let (cout, cin, k) = match shape.as_slice() {
        [o, i, k, _] => (*o, *i, *k),
        [o, i] => (*o, *i, 1),
        _ => return Err(Error::Model(format!("{prefix}.weight has shape {shape:?}, expected 2 or 4 dims"))),
    };
    if k == 3 {
        raw = repack_conv3x3(&raw, cout, cin);
    }
    Ok(Conv {
        w: gpu.upload_bytes(&raw)?,
        b: gpu.upload_f32(&f32_values(h, &format!("{prefix}.bias"))?)?,
        cin,
        cout,
        k,
    })
}

fn load_norm(gpu: &Gpu, h: &Header, prefix: &str) -> Result<Norm> {
    Ok(Norm {
        g: gpu.upload_f32(&f32_values(h, &format!("{prefix}.weight"))?)?,
        b: gpu.upload_f32(&f32_values(h, &format!("{prefix}.bias"))?)?,
    })
}

fn load_resnet(gpu: &Gpu, h: &Header, p: &str) -> Result<Resnet> {
    let short = if h.get(&format!("{p}.conv_shortcut.weight")).is_some() {
        Some(load_conv(gpu, h, &format!("{p}.conv_shortcut"))?)
    } else {
        None
    };
    Ok(Resnet {
        n1: load_norm(gpu, h, &format!("{p}.norm1"))?,
        c1: load_conv(gpu, h, &format!("{p}.conv1"))?,
        n2: load_norm(gpu, h, &format!("{p}.norm2"))?,
        c2: load_conv(gpu, h, &format!("{p}.conv2"))?,
        short,
    })
}

fn load_attn(gpu: &Gpu, h: &Header, p: &str) -> Result<Attn> {
    Ok(Attn {
        norm: load_norm(gpu, h, &format!("{p}.group_norm"))?,
        q: load_conv(gpu, h, &format!("{p}.to_q"))?,
        k: load_conv(gpu, h, &format!("{p}.to_k"))?,
        v: load_conv(gpu, h, &format!("{p}.to_v"))?,
        o: load_conv(gpu, h, &format!("{p}.to_out.0"))?,
    })
}

fn free_conv(gpu: &Gpu, c: Conv) {
    gpu.free(c.w);
    gpu.free(c.b);
}

fn free_norm(gpu: &Gpu, n: Norm) {
    gpu.free(n.g);
    gpu.free(n.b);
}

fn free_resnet(gpu: &Gpu, r: Resnet) {
    free_norm(gpu, r.n1);
    free_conv(gpu, r.c1);
    free_norm(gpu, r.n2);
    free_conv(gpu, r.c2);
    if let Some(s) = r.short {
        free_conv(gpu, s);
    }
}

fn free_attn(gpu: &Gpu, a: Attn) {
    free_norm(gpu, a.norm);
    free_conv(gpu, a.q);
    free_conv(gpu, a.k);
    free_conv(gpu, a.v);
    free_conv(gpu, a.o);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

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

    /// The host-side batch-norm and unpatchify steps, from the transformer reference's
    /// output, against diffusers' latents. Needs only the files.
    #[test]
    #[ignore]
    fn latents_match_pipeline_before_decode() {
        let root = model_root();
        let vae = Header::read(&root.join("vae").join("diffusion_pytorch_model.safetensors")).unwrap();
        let tref = Header::read(&root.join("refs").join("transformer_256_t500.safetensors")).unwrap();
        let vref = Header::read(&root.join("refs").join("vae_256_t500_f32.safetensors")).unwrap();
        let packed = read_f32(&tref, "output");
        let mean = f32_values(&vae, "bn.running_mean").unwrap();
        let var = f32_values(&vae, "bn.running_var").unwrap();
        let got = latents_from_packed(&packed, 16, 16, &mean, &var);
        let want = read_f32(&vref, "latents");
        let max = got.iter().zip(&want).map(|(g, w)| (g - w).abs()).fold(0f32, f32::max);
        println!("latents max abs diff {max:e}");
        assert!(max < 1e-4, "latents differ by {max}");
    }

    /// The GPU decoder against diffusers' float32 decode of the same latents.
    /// `cargo test --release flux2_vae -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn matches_diffusers_decode() {
        let root = model_root();
        let vae = Header::read(&root.join("vae").join("diffusion_pytorch_model.safetensors")).unwrap();
        let vref = Header::read(&root.join("refs").join("vae_256_t500_f32.safetensors")).unwrap();
        let latents = read_f32(&vref, "latents");
        let want = read_f32(&vref, "image");

        let gpu = Gpu::open().unwrap();
        let dec = Decoder::load(&gpu, &vae).unwrap();
        let got = dec.decode(&gpu, &latents, 32, 32).unwrap();
        let err = rel_rms(&got, &want);
        let max = got.iter().zip(&want).map(|(g, w)| (g - w).abs()).fold(0f32, f32::max);
        println!("decode: relative RMS {err:e}, max abs {max:e}, {} values", got.len());
        dec.destroy(&gpu);
        assert_eq!(got.len(), want.len());
        assert!(err < 1e-3, "relative RMS error {err}");
    }

    /// Timing and memory of one full-frame decode at 1088x1920 (latent 136x240), with random
    /// latents. `cargo test --release flux2_vae -- --ignored --nocapture full_frame`
    #[test]
    #[ignore]
    fn full_frame_decode_timing() {
        let root = model_root();
        let vae = Header::read(&root.join("vae").join("diffusion_pytorch_model.safetensors")).unwrap();
        let (h, w) = (136, 240);
        let latents: Vec<f32> = crate::flux2_pipeline::gaussian_noise(3, LATENT_CHANNELS * h * w);
        let gpu = Gpu::open().unwrap();
        let dec = Decoder::load(&gpu, &vae).unwrap();
        let t0 = std::time::Instant::now();
        let img = dec.decode(&gpu, &latents, h, w).unwrap();
        let (_, peak) = gpu.device_bytes();
        println!(
            "full-frame decode 1088x1920: {:.1} s, {} values, peak device memory {:.2} GiB",
            t0.elapsed().as_secs_f64(),
            img.len(),
            peak as f64 / (1u64 << 30) as f64
        );
        dec.destroy(&gpu);
    }
}
