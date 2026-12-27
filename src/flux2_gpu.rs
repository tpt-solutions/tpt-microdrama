//! The FLUX.2 klein transformer forward pass on the Vulkan GPU.
//!
//! Mirrors diffusers' `Flux2Transformer2DModel.forward` for one call with no
//! guidance and no reference images. Text and image tokens share one sequence
//! (text first) in the attention blocks, and attention is full, not causal.
//! Weights are read as raw bf16 and uploaded one tensor at a time, freed after
//! their op. Small host work (the timestep embedding and the RoPE tables) is
//! done in f64/f32 on the CPU, as diffusers does.

use crate::error::{Error, Result};
use crate::flux2::TransformerConfig;
use crate::gpu::{Buf, Gpu, Ops, View};
use crate::qwen3;
use crate::safetensors::{Dtype, Header, TensorInfo};

/// One call's inputs, as the pipeline passes them.
pub struct Inputs<'a> {
    /// Packed latents, `[img_tokens, in_channels]`.
    pub hidden: &'a [f32],
    /// Image position ids, `[img_tokens, 4]`.
    pub img_ids: &'a [i64],
    /// Prompt embeddings, `[txt_tokens, joint_attention_dim]`.
    pub encoder: &'a [f32],
    /// Text position ids, `[txt_tokens, 4]`.
    pub txt_ids: &'a [i64],
    /// The value the pipeline passes, in `[0, 1]`. The model scales it by 1000.
    pub timestep: f32,
}

/// Shared sizes and handles for every block.
struct Ctx<'a> {
    gpu: &'a Gpu,
    ops: &'a Ops,
    header: &'a Header,
    /// Bf16 weights from the reader thread, in forward-pass order.
    feed: &'a std::sync::mpsc::Receiver<Fed>,
    /// Inner width: heads times head dimension.
    h: usize,
    nh: usize,
    hd: usize,
    /// Feed-forward hidden width, before the gated doubling.
    m: usize,
    eps: f32,
}

/// Cos and sin tables for the joint `[txt, img]` sequence, `[seq, hd]` each.
struct Rope {
    cos: Buf,
    sin: Buf,
}

/// One bf16 weight read ahead of use: its name and its raw bytes.
type Fed = (String, Result<Vec<u8>>);

/// Runs the transformer once and returns the predicted output, `[img_tokens, in_channels]`.
///
/// A reader thread reads the bf16 weights ahead of use, in the order the forward
/// pass needs them, through a bounded queue. The GPU work then overlaps the file
/// reads. The queue holds at most a few weights, so read-ahead memory stays small.
pub fn forward(gpu: &Gpu, ops: &Ops, header: &Header, cfg: &TransformerConfig, inp: &Inputs) -> Result<Vec<f32>> {
    let names = bf16_sequence(cfg);
    let (tx, rx) = std::sync::mpsc::sync_channel::<Fed>(3);
    std::thread::scope(move |s| {
        s.spawn(move || {
            for name in names {
                let bytes = read_bf16(header, &name);
                if tx.send((name, bytes)).is_err() {
                    break; // the consumer stopped early
                }
            }
        });
        let result = run(gpu, ops, header, cfg, inp, &rx);
        drop(rx);
        result
    })
}

/// The bf16 weights in the order [`run`] loads them. [`bf16_buf`] checks each one
/// against this order, so any drift between the two shows up as an error.
fn bf16_sequence(cfg: &TransformerConfig) -> Vec<String> {
    let mut v: Vec<String> = [
        "double_stream_modulation_img.linear.weight",
        "double_stream_modulation_txt.linear.weight",
        "single_stream_modulation.linear.weight",
        "norm_out.linear.weight",
        "x_embedder.weight",
        "context_embedder.weight",
    ]
    .map(String::from)
    .to_vec();
    for b in 0..cfg.num_layers {
        let p = format!("transformer_blocks.{b}");
        for name in [
            "attn.to_q", "attn.to_k", "attn.to_v", "attn.add_q_proj", "attn.add_k_proj",
            "attn.add_v_proj", "attn.to_out.0", "attn.to_add_out",
        ] {
            v.push(format!("{p}.{name}.weight"));
        }
        for ff in ["ff", "ff_context"] {
            v.push(format!("{p}.{ff}.linear_in.weight"));
            v.push(format!("{p}.{ff}.linear_out.weight"));
        }
    }
    for b in 0..cfg.num_single_layers {
        let p = format!("single_transformer_blocks.{b}");
        v.push(format!("{p}.attn.to_qkv_mlp_proj.weight"));
        v.push(format!("{p}.attn.to_out.weight"));
    }
    v.push("proj_out.weight".into());
    v
}

fn run(
    gpu: &Gpu,
    ops: &Ops,
    header: &Header,
    cfg: &TransformerConfig,
    inp: &Inputs,
    feed: &std::sync::mpsc::Receiver<Fed>,
) -> Result<Vec<f32>> {
    let h = cfg.inner_dim();
    let ctx = Ctx {
        gpu,
        ops,
        header,
        feed,
        h,
        nh: cfg.num_attention_heads,
        hd: cfg.attention_head_dim,
        m: cfg.mlp_dim(),
        eps: cfg.eps as f32,
    };
    let ni = inp.img_ids.len() / 4;
    let nt = inp.txt_ids.len() / 4;
    let in_ch = cfg.in_channels;
    if inp.hidden.len() != ni * in_ch {
        return Err(Error::Model(format!("hidden has {} values, expected {}", inp.hidden.len(), ni * in_ch)));
    }
    if inp.encoder.len() != nt * cfg.joint_attention_dim {
        return Err(Error::Model("encoder_hidden_states has the wrong size".into()));
    }

    // Timestep embedding (host), then the modulation vectors (GPU). Every
    // modulation is a linear layer on silu(temb).
    let temb = time_embedding(&ctx, cfg, inp.timestep)?;
    let temb_silu: Vec<f32> = temb.iter().map(|&v| qwen3::silu(v)).collect();
    let temb_b = gpu.upload_f32(&temb_silu)?;
    let mod_img = proj(&ctx, &temb_b, 1, "double_stream_modulation_img.linear.weight", 6 * h, h)?;
    let mod_txt = proj(&ctx, &temb_b, 1, "double_stream_modulation_txt.linear.weight", 6 * h, h)?;
    let mod_single = proj(&ctx, &temb_b, 1, "single_stream_modulation.linear.weight", 3 * h, h)?;
    let ada = proj(&ctx, &temb_b, 1, "norm_out.linear.weight", 2 * h, h)?;
    gpu.free(temb_b);

    // Input projections.
    let hidden_b = gpu.upload_f32(inp.hidden)?;
    let img = proj(&ctx, &hidden_b, ni, "x_embedder.weight", h, in_ch)?;
    gpu.free(hidden_b);
    let enc_b = gpu.upload_f32(inp.encoder)?;
    let txt = proj(&ctx, &enc_b, nt, "context_embedder.weight", h, cfg.joint_attention_dim)?;
    gpu.free(enc_b);

    // Rotary tables: text positions first, then image, matching the sequence.
    let rope = rope_for(&ctx, cfg, inp.txt_ids, inp.img_ids)?;

    for b in 0..cfg.num_layers {
        double_block(&ctx, &rope, b, &img, &txt, &mod_img, &mod_txt, ni, nt)?;
    }

    // Concatenate [txt, img] for the single-stream blocks.
    let seq = nt + ni;
    let x = join_rows(&ctx, &txt, nt, &img, ni)?;
    gpu.free(txt);
    gpu.free(img);
    for b in 0..cfg.num_single_layers {
        single_block(&ctx, &rope, b, &x, &mod_single, seq)?;
    }

    // Keep the image tokens, then AdaLN (scale first, then shift) and the output projection.
    let img_out = rows_of(&ctx, &x, nt, ni)?;
    gpu.free(x);
    let scale = vec_slice(&ctx, &ada, 2 * h, 0, h)?;
    let shift = vec_slice(&ctx, &ada, 2 * h, h, h)?;
    let normed = ops.ln_modulate(gpu, &img_out, ni, h, &scale, &shift, ctx.eps)?;
    let out = proj(&ctx, &normed, ni, "proj_out.weight", cfg.in_channels, h)?;
    let result = gpu.download_f32(&out, ni * cfg.in_channels)?;
    for buf in [img_out, scale, shift, normed, out, mod_img, mod_txt, mod_single, ada] {
        gpu.free(buf);
    }
    rope.free(gpu);
    Ok(result)
}

impl Rope {
    fn free(self, gpu: &Gpu) {
        gpu.free(self.cos);
        gpu.free(self.sin);
    }
}

/// Timestep embedding: sinusoid of `1000 * t` (cos half first), then
/// `linear_1`, SiLU, `linear_2`. No biases. Returns `temb`, not yet activated.
fn time_embedding(c: &Ctx, cfg: &TransformerConfig, t: f32) -> Result<Vec<f32>> {
    let chan = cfg.timestep_guidance_channels;
    let half = chan / 2;
    // diffusers computes `timestep.to(bf16) * 1000` in bf16, so the product is rounded to
    // bf16 (0.9570 * 1000 = 957 becomes 956 or 960). The embedding depends on it.
    let t = crate::flux2_pipeline::round_bf16(crate::flux2_pipeline::round_bf16(t) * 1000.0);
    let mut v = vec![0f32; chan];
    for i in 0..half {
        let e = -(10000f32).ln() * i as f32 / half as f32;
        let a = t * e.exp();
        v[i] = a.cos();
        v[half + i] = a.sin();
    }
    let w1 = f32_vec(c, "time_guidance_embed.timestep_embedder.linear_1.weight")?;
    let mut x1 = qwen3::linear(&v, 1, &w1, c.h, chan);
    for e in x1.iter_mut() {
        *e = qwen3::silu(*e);
    }
    let w2 = f32_vec(c, "time_guidance_embed.timestep_embedder.linear_2.weight")?;
    Ok(qwen3::linear(&x1, 1, &w2, c.h, c.h))
}

/// Cos and sin for the joint sequence. Each axis `a` of the position ids gets
/// its own block of `axes[a]` dimensions, with frequencies `theta^(-2j/axes[a])`.
/// Each frequency fills two adjacent slots, so pairs rotate together.
fn rope_for(c: &Ctx, cfg: &TransformerConfig, txt_ids: &[i64], img_ids: &[i64]) -> Result<Rope> {
    let hd = c.hd;
    let (tc, ts) = rope_tables(txt_ids, &cfg.axes_dims_rope, cfg.rope_theta);
    let (ic, is) = rope_tables(img_ids, &cfg.axes_dims_rope, cfg.rope_theta);
    if cfg.axes_dims_rope.iter().sum::<usize>() != hd {
        return Err(Error::Model("axes_dims_rope does not add up to the head dimension".into()));
    }
    let cos: Vec<f32> = tc.into_iter().chain(ic).collect();
    let sin: Vec<f32> = ts.into_iter().chain(is).collect();
    debug_assert_eq!(cos.len(), (txt_ids.len() / 4 + img_ids.len() / 4) * hd);
    Ok(Rope {
        cos: c.gpu.upload_f32(&cos)?,
        sin: c.gpu.upload_f32(&sin)?,
    })
}

/// Host tables for one id set, `[n, hd]` each, computed in f64 like diffusers.
fn rope_tables(ids: &[i64], axes: &[usize], theta: f64) -> (Vec<f32>, Vec<f32>) {
    let n_axes = axes.len();
    let hd: usize = axes.iter().sum();
    let n = ids.len() / n_axes;
    let mut cos = vec![0f32; n * hd];
    let mut sin = vec![0f32; n * hd];
    for t in 0..n {
        let mut off = 0;
        for (a, &ad) in axes.iter().enumerate() {
            let pos = ids[t * n_axes + a] as f64;
            for j in 0..ad / 2 {
                let freq = 1.0 / theta.powf(2.0 * j as f64 / ad as f64);
                let (s, co) = (pos * freq).sin_cos();
                let i = t * hd + off + 2 * j;
                cos[i] = co as f32;
                cos[i + 1] = co as f32;
                sin[i] = s as f32;
                sin[i + 1] = s as f32;
            }
            off += ad;
        }
    }
    (cos, sin)
}

/// One double-stream block: separate image and text streams, joint attention.
#[allow(clippy::too_many_arguments)]
fn double_block(
    c: &Ctx,
    rope: &Rope,
    b: usize,
    img: &Buf,
    txt: &Buf,
    mod_img: &Buf,
    mod_txt: &Buf,
    ni: usize,
    nt: usize,
) -> Result<()> {
    let (h, gpu, ops) = (c.h, c.gpu, c.ops);
    let p = format!("transformer_blocks.{b}");
    // Modulation order from the model: shift, scale, gate for attention, then the same for the feed-forward.
    let m = |v: &Buf, i: usize| vec_slice(c, v, 6 * h, i * h, h);
    let (shift_msa, scale_msa, gate_msa) = (m(mod_img, 0)?, m(mod_img, 1)?, m(mod_img, 2)?);
    let (shift_mlp, scale_mlp, gate_mlp) = (m(mod_img, 3)?, m(mod_img, 4)?, m(mod_img, 5)?);
    let (c_shift_msa, c_scale_msa, c_gate_msa) = (m(mod_txt, 0)?, m(mod_txt, 1)?, m(mod_txt, 2)?);
    let (c_shift_mlp, c_scale_mlp, c_gate_mlp) = (m(mod_txt, 3)?, m(mod_txt, 4)?, m(mod_txt, 5)?);

    // Attention inputs, projected per stream.
    let img_n = ops.ln_modulate(gpu, img, ni, h, &scale_msa, &shift_msa, c.eps)?;
    let txt_n = ops.ln_modulate(gpu, txt, nt, h, &c_scale_msa, &c_shift_msa, c.eps)?;
    let q_i = proj(c, &img_n, ni, &format!("{p}.attn.to_q.weight"), h, h)?;
    let k_i = proj(c, &img_n, ni, &format!("{p}.attn.to_k.weight"), h, h)?;
    let v_i = proj(c, &img_n, ni, &format!("{p}.attn.to_v.weight"), h, h)?;
    let q_t = proj(c, &txt_n, nt, &format!("{p}.attn.add_q_proj.weight"), h, h)?;
    let k_t = proj(c, &txt_n, nt, &format!("{p}.attn.add_k_proj.weight"), h, h)?;
    let v_t = proj(c, &txt_n, nt, &format!("{p}.attn.add_v_proj.weight"), h, h)?;
    gpu.free(img_n);
    gpu.free(txt_n);

    let q_i = head_norm(c, q_i, ni, &format!("{p}.attn.norm_q.weight"))?;
    let k_i = head_norm(c, k_i, ni, &format!("{p}.attn.norm_k.weight"))?;
    let q_t = head_norm(c, q_t, nt, &format!("{p}.attn.norm_added_q.weight"))?;
    let k_t = head_norm(c, k_t, nt, &format!("{p}.attn.norm_added_k.weight"))?;

    // Joint attention over [txt, img].
    let seq = nt + ni;
    let q = join_rows(c, &q_t, nt, &q_i, ni)?;
    let k = join_rows(c, &k_t, nt, &k_i, ni)?;
    let v = join_rows(c, &v_t, nt, &v_i, ni)?;
    for buf in [q_t, q_i, k_t, k_i, v_t, v_i] {
        gpu.free(buf);
    }
    ops.rope_table(gpu, &q, &rope.cos, &rope.sin, (seq, c.nh, c.hd))?;
    ops.rope_table(gpu, &k, &rope.cos, &rope.sin, (seq, c.nh, c.hd))?;
    let o = ops.attention(gpu, &q, &k, &v, (seq, c.nh, c.nh, c.hd), false)?;
    gpu.free(q);
    gpu.free(k);
    gpu.free(v);

    let o_t = rows_of(c, &o, 0, nt)?;
    let o_i = rows_of(c, &o, nt, ni)?;
    gpu.free(o);
    let img_a = proj(c, &o_i, ni, &format!("{p}.attn.to_out.0.weight"), h, h)?;
    let txt_a = proj(c, &o_t, nt, &format!("{p}.attn.to_add_out.weight"), h, h)?;
    gpu.free(o_i);
    gpu.free(o_t);
    ops.gated_add(gpu, img, &gate_msa, &img_a, ni, h)?;
    ops.gated_add(gpu, txt, &c_gate_msa, &txt_a, nt, h)?;
    gpu.free(img_a);
    gpu.free(txt_a);

    feed_forward(c, img, ni, &format!("{p}.ff"), &shift_mlp, &scale_mlp, &gate_mlp)?;
    feed_forward(c, txt, nt, &format!("{p}.ff_context"), &c_shift_mlp, &c_scale_mlp, &c_gate_mlp)?;

    for buf in [
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp,
        c_shift_msa, c_scale_msa, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp,
    ] {
        gpu.free(buf);
    }
    Ok(())
}

/// Gated feed-forward (SwiGLU) with AdaLN on its input, residual into `x`.
fn feed_forward(c: &Ctx, x: &Buf, rows: usize, prefix: &str, shift: &Buf, scale: &Buf, gate: &Buf) -> Result<()> {
    let (h, m) = (c.h, c.m);
    let n = c.ops.ln_modulate(c.gpu, x, rows, h, scale, shift, c.eps)?;
    let gu = proj(c, &n, rows, &format!("{prefix}.linear_in.weight"), 2 * m, h)?;
    c.gpu.free(n);
    let act = c.ops.swiglu(c.gpu, &gu, rows, 2 * m, 0, m)?;
    c.gpu.free(gu);
    let y = proj(c, &act, rows, &format!("{prefix}.linear_out.weight"), h, m)?;
    c.gpu.free(act);
    c.ops.gated_add(c.gpu, x, gate, &y, rows, h)?;
    c.gpu.free(y);
    Ok(())
}

/// One single-stream block over the joint sequence. Attention and the
/// feed-forward share one fused input projection and one fused output projection.
fn single_block(c: &Ctx, rope: &Rope, b: usize, x: &Buf, mods: &Buf, seq: usize) -> Result<()> {
    let (h, m, gpu, ops) = (c.h, c.m, c.gpu, c.ops);
    let p = format!("single_transformer_blocks.{b}");
    let shift = vec_slice(c, mods, 3 * h, 0, h)?;
    let scale = vec_slice(c, mods, 3 * h, h, h)?;
    let gate = vec_slice(c, mods, 3 * h, 2 * h, h)?;

    let n = ops.ln_modulate(gpu, x, seq, h, &scale, &shift, c.eps)?;
    let width = 3 * h + 2 * m;
    let fused = proj(c, &n, seq, &format!("{p}.attn.to_qkv_mlp_proj.weight"), width, h)?;
    gpu.free(n);

    // Columns: [q | k | v | mlp gate | mlp up].
    let q = col_slice(c, &fused, width, 0, h, seq)?;
    let k = col_slice(c, &fused, width, h, h, seq)?;
    let v = col_slice(c, &fused, width, 2 * h, h, seq)?;
    let q = head_norm(c, q, seq, &format!("{p}.attn.norm_q.weight"))?;
    let k = head_norm(c, k, seq, &format!("{p}.attn.norm_k.weight"))?;
    ops.rope_table(gpu, &q, &rope.cos, &rope.sin, (seq, c.nh, c.hd))?;
    ops.rope_table(gpu, &k, &rope.cos, &rope.sin, (seq, c.nh, c.hd))?;
    let o = ops.attention(gpu, &q, &k, &v, (seq, c.nh, c.nh, c.hd), false)?;
    for buf in [q, k, v] {
        gpu.free(buf);
    }

    let act = ops.swiglu(gpu, &fused, seq, width, 3 * h, m)?;
    gpu.free(fused);

    // Join attention and MLP outputs, then the shared output projection.
    let cat = gpu.alloc_f32(seq * (h + m))?;
    ops.copy(gpu, &o, View::at(h), &cat, View::at(h + m), (seq, h))?;
    ops.copy(gpu, &act, View::at(m), &cat, View { width: h + m, row: 0, col: h }, (seq, m))?;
    gpu.free(o);
    gpu.free(act);
    let y = proj(c, &cat, seq, &format!("{p}.attn.to_out.weight"), h, h + m)?;
    gpu.free(cat);
    ops.gated_add(gpu, x, &gate, &y, seq, h)?;
    for buf in [shift, scale, gate, y] {
        gpu.free(buf);
    }
    Ok(())
}

/// Applies a bf16 weight: uploads the raw bytes, runs `C = A W^T`, frees the weight.
fn proj(c: &Ctx, a: &Buf, rows: usize, name: &str, out: usize, inp: usize) -> Result<Buf> {
    let w = bf16_buf(c, name)?;
    let y = c.ops.gemm(c.gpu, a, rows, &w, out, inp);
    c.gpu.free(w);
    y
}

/// Per-head RMSNorm over `rows` tokens of `hd`-wide heads. Frees its input.
fn head_norm(c: &Ctx, x: Buf, rows: usize, name: &str) -> Result<Buf> {
    let w = f32_buf(c, name)?;
    let y = c.ops.rmsnorm(c.gpu, &x, rows * c.nh, c.hd, &w, c.eps);
    c.gpu.free(w);
    c.gpu.free(x);
    y
}

/// `[a; b]` joined by rows, where `a` has `na` rows and `b` has `nb`.
fn join_rows(c: &Ctx, a: &Buf, na: usize, b: &Buf, nb: usize) -> Result<Buf> {
    let dst = c.gpu.alloc_f32((na + nb) * c.h)?;
    c.ops.copy(c.gpu, a, View::at(c.h), &dst, View::at(c.h), (na, c.h))?;
    c.ops.copy(c.gpu, b, View::at(c.h), &dst, View { width: c.h, row: na, col: 0 }, (nb, c.h))?;
    Ok(dst)
}

/// Rows `row0..row0+rows` of a `[_, h]` buffer, as a new buffer.
fn rows_of(c: &Ctx, src: &Buf, row0: usize, rows: usize) -> Result<Buf> {
    let dst = c.gpu.alloc_f32(rows * c.h)?;
    c.ops.copy(c.gpu, src, View { width: c.h, row: row0, col: 0 }, &dst, View::at(c.h), (rows, c.h))?;
    Ok(dst)
}

/// Columns `col0..col0+w` of a `[rows, width]` buffer, as a new `[rows, w]` buffer.
fn col_slice(c: &Ctx, src: &Buf, width: usize, col0: usize, w: usize, rows: usize) -> Result<Buf> {
    let dst = c.gpu.alloc_f32(rows * w)?;
    c.ops.copy(c.gpu, src, View { width, row: 0, col: col0 }, &dst, View::at(w), (rows, w))?;
    Ok(dst)
}

/// Elements `start..start+len` of a `[total]` vector, as a new buffer.
fn vec_slice(c: &Ctx, src: &Buf, total: usize, start: usize, len: usize) -> Result<Buf> {
    col_slice(c, src, total, start, len, 1)
}

/// Uploads a bf16 tensor's raw bytes. The caller frees the buffer.
fn bf16_buf(c: &Ctx, name: &str) -> Result<Buf> {
    let (got, bytes) = c
        .feed
        .recv()
        .map_err(|_| Error::Model("weight reader stopped before the forward pass finished".into()))?;
    if got != name {
        return Err(Error::Model(format!("weight order mismatch: expected {name}, reader sent {got}")));
    }
    c.gpu.upload_bytes(&bytes?)
}

/// Reads a bf16 tensor's raw bytes from the file. Runs on the reader thread.
fn read_bf16(header: &Header, name: &str) -> Result<Vec<u8>> {
    let (info, bytes) = read_tensor(header, name)?;
    if info.dtype != Dtype::BF16 {
        return Err(Error::Model(format!("{name} is {:?}, expected BF16", info.dtype)));
    }
    Ok(bytes)
}

/// Uploads a bf16 tensor widened to f32 (used for the small RMSNorm weights).
fn f32_buf(c: &Ctx, name: &str) -> Result<Buf> {
    c.gpu.upload_f32(&f32_vec(c, name)?)
}

/// Reads a bf16 tensor as f32 on the host.
fn f32_vec(c: &Ctx, name: &str) -> Result<Vec<f32>> {
    let (info, bytes) = read_tensor(c.header, name)?;
    if info.dtype != Dtype::BF16 {
        return Err(Error::Model(format!("{name} is {:?}, expected BF16", info.dtype)));
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
        .collect())
}

fn read_tensor<'h>(header: &'h Header, name: &str) -> Result<(&'h TensorInfo, Vec<u8>)> {
    let info = header
        .get(name)
        .ok_or_else(|| Error::Model(format!("transformer tensor '{name}' is missing")))?;
    Ok((info, header.read_bytes(info)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn read_f32(h: &Header, name: &str) -> Vec<f32> {
        let t = h.get(name).unwrap();
        h.read_bytes(t)
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn read_i64(h: &Header, name: &str) -> Vec<i64> {
        let t = h.get(name).unwrap();
        h.read_bytes(t)
            .unwrap()
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    /// Full transformer call against diffusers' output (bf16, CPU). Needs the GPU,
    /// the weights and the reference. It runs for a while, so it is ignored by default:
    /// `cargo test --release flux2_gpu -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn matches_diffusers_transformer_output() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models").join("flux2-klein-4b");
        let ref_path = dir.join("refs").join("transformer_256_t500.safetensors");
        let weights_path = dir.join("transformer").join("diffusion_pytorch_model.safetensors");
        if !ref_path.exists() || !weights_path.exists() {
            eprintln!("skipped: model weights or reference not present");
            return;
        }
        let cfg = TransformerConfig::read(&dir).unwrap();
        let refh = Header::read(&ref_path).unwrap();
        let hidden = read_f32(&refh, "hidden_states");
        let encoder = read_f32(&refh, "encoder_hidden_states");
        let img_ids = read_i64(&refh, "img_ids");
        let txt_ids = read_i64(&refh, "txt_ids");
        let timestep = read_f32(&refh, "timestep")[0];
        let want = read_f32(&refh, "output");

        let wh = Header::read(&weights_path).unwrap();
        crate::flux2::check_transformer(&cfg, &wh).unwrap();

        let gpu = Gpu::open().unwrap();
        let ops = Ops::new(&gpu).unwrap();
        let t0 = std::time::Instant::now();
        let got = forward(
            &gpu,
            &ops,
            &wh,
            &cfg,
            &Inputs { hidden: &hidden, img_ids: &img_ids, encoder: &encoder, txt_ids: &txt_ids, timestep },
        )
        .unwrap();
        println!("transformer forward on the GPU: {:.1} s", t0.elapsed().as_secs_f64());

        assert_eq!(got.len(), want.len());
        let err: f64 = got.iter().zip(&want).map(|(g, w)| ((g - w) as f64).powi(2)).sum();
        let norm: f64 = want.iter().map(|w| (*w as f64).powi(2)).sum();
        let rel = (err / norm).sqrt();
        println!("gpu transformer vs diffusers: relative RMS {rel:.5}");
        assert!(rel < 0.02, "relative RMS error {rel} is too large");

        // The float32-activation reference (tools/refgen/transformer_ref_f32act.py)
        // removes diffusers' bf16 rounding of activations. This is the tight comparison.
        let f32act_path = dir.join("refs").join("transformer_256_t500_f32act.safetensors");
        if f32act_path.exists() {
            let f32h = Header::read(&f32act_path).unwrap();
            let want32 = read_f32(&f32h, "output");
            let err: f64 = got.iter().zip(&want32).map(|(g, w)| ((g - w) as f64).powi(2)).sum();
            let norm: f64 = want32.iter().map(|w| (*w as f64).powi(2)).sum();
            let rel32 = (err / norm).sqrt();
            println!("gpu transformer vs float32-activation diffusers: relative RMS {rel32:.5}");
            assert!(rel32 < 0.005, "relative RMS error {rel32} against float32 activations is too large");
        }
    }

    /// Time for one transformer call at the 1088x1920 frame's length: 68x120 = 8160 image
    /// tokens and 512 text tokens. Random inputs, so only the time matters here.
    /// `cargo test --release full_frame_call_timing -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn full_frame_call_timing() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models").join("flux2-klein-4b");
        let weights_path = dir.join("transformer").join("diffusion_pytorch_model.safetensors");
        if !weights_path.exists() {
            eprintln!("skipped: model weights not present");
            return;
        }
        let cfg = TransformerConfig::read(&dir).unwrap();
        let wh = Header::read(&weights_path).unwrap();
        let gpu = Gpu::open().unwrap();
        let ops = Ops::new(&gpu).unwrap();
        let (gh, gw) = (68usize, 120usize);
        let n = gh * gw;
        let hidden: Vec<f32> = (0..n * cfg.in_channels).map(|i| ((i % 97) as f32 - 48.0) / 50.0).collect();
        let encoder: Vec<f32> = (0..512 * cfg.joint_attention_dim).map(|i| ((i % 89) as f32 - 44.0) / 40.0).collect();
        let img_ids: Vec<i64> = (0..gh).flat_map(|r| (0..gw).flat_map(move |c| [0, r as i64, c as i64, 0])).collect();
        let txt_ids: Vec<i64> = (0..512).flat_map(|l| [0, 0, 0, l as i64]).collect();
        let t0 = std::time::Instant::now();
        let out = forward(&gpu, &ops, &wh, &cfg, &Inputs { hidden: &hidden, img_ids: &img_ids, encoder: &encoder, txt_ids: &txt_ids, timestep: 0.5 }).unwrap();
        let (_, peak) = gpu.device_bytes();
        println!(
            "transformer call at 8160 image + 512 text tokens: {:.1} s, output {} values, peak device memory {:.2} GiB",
            t0.elapsed().as_secs_f64(),
            out.len(),
            peak as f64 / (1u64 << 30) as f64
        );
    }
}
