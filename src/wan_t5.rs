//! The umT5-XXL text encoder of Wan2.1 on the Vulkan GPU.
//!
//! Mirrors `tools/refgen/t5_ref.py` step for step: RMS layer norms without mean or bias,
//! bias-free q/k/v/o projections with no 1/sqrt(d) scale, a per-block bidirectional relative
//! position bias, a gated GELU (tanh) feed-forward, and padded keys masked. Output rows past
//! the prompt length are zero, as Wan pads its context.
//!
//! Weights are bf16 in the checkpoint and are streamed one tensor at a time: a projection's
//! raw bytes go straight to the GEMM, which widens them on the device, and norm weights are
//! converted to f32 on the host. The embedding lookup reads only the rows the prompt uses.

use std::path::Path;

use crate::error::{Error, Result};
use crate::gpu::{Buf, Gpu, Kernel, Ops};
use crate::safetensors::Header;
use crate::unigram::Unigram;

/// Prompt length the encoder works at; Wan pads or truncates to this.
pub const TEXT_LEN: usize = 512;
const DIM: usize = 4096;
const HEADS: usize = 64;
const HEAD_DIM: usize = 64;
const FFN: usize = 10240;
const LAYERS: usize = 24;
const BUCKETS: usize = 32;
const MAX_DISTANCE: f64 = 128.0;
const EPS: f32 = 1e-6;
/// Token id the prompt is padded with (the umT5 pad token).
const PAD: u32 = 0;
/// End-of-sequence token id, appended to every prompt.
const EOS: u32 = 1;

const CHECKPOINT: &str = "models_t5_umt5-xxl-enc-bf16.safetensors";
const T5_ATTENTION: &[u8] = include_bytes!("../shaders/t5_attention.spv");
const GELU_MUL: &[u8] = include_bytes!("../shaders/gelu_mul.spv");

/// The encoder's output for one prompt.
pub struct Encoding {
    /// `[TEXT_LEN][4096]` hidden states, row-major; rows past `valid` are zero.
    pub states: Vec<f32>,
    /// Number of real tokens, including the end-of-sequence token.
    pub valid: usize,
}

/// Relative position bucket of key `j` minus query `i`, bidirectional, as in T5.
pub fn relative_bucket(rel: i64) -> u32 {
    let n = (BUCKETS / 2) as i64;
    let mut ret = if rel > 0 { n } else { 0 };
    let rel = rel.abs();
    let max_exact = n / 2;
    if rel < max_exact {
        return (ret + rel) as u32;
    }
    let large = max_exact
        + ((rel as f64 / max_exact as f64).ln() / (MAX_DISTANCE / max_exact as f64).ln() * (n - max_exact) as f64) as i64;
    ret += large.min(n - 1);
    ret as u32
}

/// Bucket table `[TEXT_LEN][TEXT_LEN]` as u32, indexed `i * TEXT_LEN + j` for query i, key j.
fn bucket_table() -> Vec<u32> {
    let mut t = Vec::with_capacity(TEXT_LEN * TEXT_LEN);
    for i in 0..TEXT_LEN {
        for j in 0..TEXT_LEN {
            t.push(relative_bucket(j as i64 - i as i64));
        }
    }
    t
}

/// Collapses runs of whitespace, as Wan's tokenizer cleaning does.
pub fn clean(prompt: &str) -> String {
    prompt.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub struct Encoder {
    header: Header,
    tokenizer: Unigram,
    ops: Ops,
    attention: Kernel,
    gelu: Kernel,
}

impl Encoder {
    /// Opens the checkpoint in `dir` (the Wan2.1 model folder) and its tokenizer.
    pub fn open(gpu: &Gpu, dir: &Path) -> Result<Encoder> {
        let header = Header::read(&dir.join(CHECKPOINT))?;
        let tokenizer = Unigram::from_file(&dir.join("google").join("umt5-xxl").join("tokenizer.json"), EOS)?;
        Ok(Encoder {
            header,
            tokenizer,
            ops: Ops::new(gpu)?,
            attention: gpu.kernel(T5_ATTENTION, 6, 16)?,
            gelu: gpu.kernel(GELU_MUL, 2, 4)?,
        })
    }

    pub fn destroy(self, gpu: &Gpu) {
        self.attention.destroy(gpu);
        self.gelu.destroy(gpu);
        self.ops.destroy(gpu);
    }

    /// Hidden states for one prompt.
    pub fn encode(&self, gpu: &Gpu, prompt: &str) -> Result<Encoding> {
        let mut ids = self.tokenizer.encode(&clean(prompt))?;
        ids.truncate(TEXT_LEN);
        let valid = ids.len();
        ids.resize(TEXT_LEN, PAD);

        // Host-side embedding: only the rows this prompt uses are read from the file.
        let embed = self.tensor("token_embedding.weight")?;
        let row_bytes = DIM * 2;
        let mut host = Vec::with_capacity(TEXT_LEN * DIM);
        for &id in &ids {
            let bytes = self.header.read_range(embed, id as u64 * row_bytes as u64, row_bytes)?;
            host.extend(bf16_to_f32(&bytes));
        }
        let mut x = gpu.upload_f32(&host)?;
        drop(host);

        let buckets = gpu.upload_bytes(&bucket_table().iter().flat_map(|b| b.to_le_bytes()).collect::<Vec<u8>>())?;
        for layer in 0..LAYERS {
            x = self.block(gpu, x, layer, &buckets, valid)?;
        }
        gpu.free(buckets);

        let norm = self.f32_buf(gpu, "norm.weight")?;
        let y = self.ops.rmsnorm(gpu, &x, TEXT_LEN, DIM, &norm, EPS)?;
        gpu.free(norm);
        gpu.free(x);

        let mut states = gpu.download_f32(&y, TEXT_LEN * DIM)?;
        gpu.free(y);
        states[valid * DIM..].fill(0.0);
        Ok(Encoding { states, valid })
    }

    /// One encoder block. Takes the residual stream and returns it updated.
    fn block(&self, gpu: &Gpu, x: Buf, layer: usize, buckets: &Buf, valid: usize) -> Result<Buf> {
        let ops = &self.ops;
        let p = format!("blocks.{layer}.");
        let name = |s: &str| format!("{p}{s}");

        // Self-attention.
        let norm1 = self.f32_buf(gpu, &name("norm1.weight"))?;
        let hn = ops.rmsnorm(gpu, &x, TEXT_LEN, DIM, &norm1, EPS)?;
        gpu.free(norm1);
        let q = self.proj(gpu, &hn, &name("attn.q.weight"))?;
        let k = self.proj(gpu, &hn, &name("attn.k.weight"))?;
        let v = self.proj(gpu, &hn, &name("attn.v.weight"))?;
        gpu.free(hn);

        let bias = self.f32_buf(gpu, &name("pos_embedding.embedding.weight"))?;
        let attn = gpu.alloc_f32(TEXT_LEN * DIM)?;
        let push = [TEXT_LEN as u32, valid as u32, HEADS as u32, HEAD_DIM as u32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>();
        let groups = (TEXT_LEN * HEADS).div_ceil(64) as u32;
        gpu.dispatch(&self.attention, &[&q, &k, &v, &attn, buckets, &bias], &push, [groups, 1, 1])?;
        gpu.free(q);
        gpu.free(k);
        gpu.free(v);
        gpu.free(bias);

        let o = self.proj(gpu, &attn, &name("attn.o.weight"))?;
        gpu.free(attn);
        ops.add_assign(gpu, &x, &o, TEXT_LEN * DIM)?;
        gpu.free(o);

        // Gated GELU feed-forward.
        let norm2 = self.f32_buf(gpu, &name("norm2.weight"))?;
        let hn2 = ops.rmsnorm(gpu, &x, TEXT_LEN, DIM, &norm2, EPS)?;
        gpu.free(norm2);
        let g = self.proj_to(gpu, &hn2, &name("ffn.gate.0.weight"), FFN, DIM)?;
        let u = self.proj_to(gpu, &hn2, &name("ffn.fc1.weight"), FFN, DIM)?;
        gpu.free(hn2);
        let n = (TEXT_LEN * FFN) as u32;
        gpu.dispatch(&self.gelu, &[&g, &u], &n.to_le_bytes(), [n.div_ceil(256), 1, 1])?;
        gpu.free(u);
        let d = self.proj_to(gpu, &g, &name("ffn.fc2.weight"), DIM, FFN)?;
        gpu.free(g);
        ops.add_assign(gpu, &x, &d, TEXT_LEN * DIM)?;
        gpu.free(d);
        Ok(x)
    }

    /// `hn` (TEXT_LEN rows of DIM) times the named weight, `[DIM][DIM]`.
    fn proj(&self, gpu: &Gpu, hn: &Buf, name: &str) -> Result<Buf> {
        self.proj_to(gpu, hn, name, DIM, DIM)
    }

    /// `a` (TEXT_LEN rows of `inp`) times the named weight `[out][inp]` (raw bf16).
    fn proj_to(&self, gpu: &Gpu, a: &Buf, name: &str, out: usize, inp: usize) -> Result<Buf> {
        let w = self.bf16_buf(gpu, name)?;
        let y = self.ops.gemm(gpu, a, TEXT_LEN, &w, out, inp);
        gpu.free(w);
        y
    }

    fn tensor(&self, name: &str) -> Result<&crate::safetensors::TensorInfo> {
        self.header.get(name).ok_or_else(|| Error::Model(format!("{CHECKPOINT} has no tensor {name}")))
    }

    fn bf16_buf(&self, gpu: &Gpu, name: &str) -> Result<Buf> {
        let t = self.tensor(name)?;
        gpu.upload_bytes(&self.header.read_bytes(t)?)
    }

    fn f32_buf(&self, gpu: &Gpu, name: &str) -> Result<Buf> {
        let t = self.tensor(name)?;
        gpu.upload_f32(&bf16_to_f32(&self.header.read_bytes(t)?))
    }
}

/// Little-endian bf16 values widened to f32.
fn bf16_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_follow_t5() {
        assert_eq!(relative_bucket(0), 0);
        assert_eq!(relative_bucket(-1), 1);
        assert_eq!(relative_bucket(-7), 7);
        assert_eq!(relative_bucket(-8), 8);
        assert_eq!(relative_bucket(1), 17);
        assert_eq!(relative_bucket(7), 23);
        assert_eq!(relative_bucket(-100000), 15);
        assert_eq!(relative_bucket(100000), 31);
    }

    /// The encoder matches the PyTorch reference (`tools/refgen/t5_ref.py`) on two prompts.
    /// Needs the Wan2.1 folder with the converted checkpoint, the reference file, and a GPU.
    #[test]
    #[ignore = "needs models/wan2.1-t2v-1.3b and its reference; run with --ignored --nocapture"]
    fn matches_reference() {
        let dir = Path::new("models/wan2.1-t2v-1.3b");
        let refs = dir.join("refs").join("t5_two_prompts.safetensors");
        let Ok(gpu) = Gpu::open() else { return };
        let enc = Encoder::open(&gpu, dir).unwrap();
        let rh = Header::read(&refs).unwrap();
        let counts = rh.get("counts").unwrap();
        let cb = rh.read_bytes(counts).unwrap();
        let counts: Vec<i64> = cb.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect();
        let prompts = [
            "A woman in a red coat runs across a rain-soaked station platform at night.",
            "Close-up: she finds the letter and reads it, shaking.",
        ];
        for (i, prompt) in prompts.iter().enumerate() {
            let got = enc.encode(&gpu, prompt).unwrap();
            assert_eq!(got.valid as i64, counts[i], "token count for prompt {i}");
            let t = rh.get(&format!("prompt{i}")).unwrap();
            let want: Vec<f32> = rh
                .read_bytes(t)
                .unwrap()
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            let n = got.valid * DIM;
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for k in 0..n {
                let d = (got.states[k] - want[k]) as f64;
                num += d * d;
                den += (want[k] as f64).powi(2);
            }
            let rel = (num / den).sqrt();
            let pad = got.states[n..].iter().fold(0.0f32, |m, v| m.max(v.abs()));
            println!("prompt {i}: {} tokens, relative RMS {rel:.5} over real rows, padding max {pad}", got.valid);
            assert!(rel < 0.02, "prompt {i}: relative RMS {rel}");
            assert_eq!(pad, 0.0);
        }
        enc.destroy(&gpu);
    }
}
