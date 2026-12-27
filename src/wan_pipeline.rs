//! The Wan2.1 T2V 1.3B clip pipeline: prompt in, AV1 MP4 out.
//!
//! Stages, each opened and freed in turn so that only one large model is resident:
//! umT5 encodes the prompt and the negative prompt; the diffusion transformer runs the
//! flow-match sampler with classifier-free guidance (two transformer passes per step); the
//! VAE decodes the latent a frame at a time; the frames go through rav1e and into an MP4.

use std::path::Path;
use std::time::Instant;

use crate::error::Result;
use crate::export::{mux_mp4, EncodeTuning, Metadata, VideoEncoder};
use crate::flux2_pipeline::gaussian_noise;
use crate::frame::Frame;
use crate::gpu::Gpu;
use crate::wan_dit::{Dit, LATENT_CHANNELS};
use crate::wan_sample::{self, Solver};
use crate::wan_t5;
use crate::wan_vae::{Video, Vae};
use crate::Error;

/// What to render. `frames` must be 4k + 1; `width` and `height` must be multiples of 16.
#[derive(Debug, Clone)]
pub struct ClipOptions {
    pub prompt: String,
    /// The unconditional prompt for guidance. Empty by default.
    pub negative: String,
    pub frames: usize,
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    /// Classifier-free guidance scale. Wan's default for T2V is 6.
    pub guidance: f32,
    pub seed: u64,
    pub fps: u32,
    pub solver: Solver,
    /// Flow-matching time shift. Wan's CLI defaults to 5.0; the README recommends 8 for T2V-1.3B.
    pub shift: f32,
}

impl ClipOptions {
    pub fn check(&self) -> Result<()> {
        if self.frames % 4 != 1 {
            return Err(Error::Model(format!("frames must be 4k + 1, got {}", self.frames)));
        }
        if self.width % 16 != 0 || self.height % 16 != 0 {
            return Err(Error::Model(format!(
                "width and height must be multiples of 16, got {}x{}",
                self.width, self.height
            )));
        }
        if self.steps == 0 {
            return Err(Error::Model("steps must be at least 1".into()));
        }
        Ok(())
    }
}

/// Generates the decoded video for `opts`. `log` receives progress lines.
pub fn generate(gpu: &Gpu, model_dir: &Path, opts: &ClipOptions, log: &mut dyn FnMut(String)) -> Result<Video> {
    opts.check()?;
    let (lf, lh, lw) = ((opts.frames - 1) / 4 + 1, opts.height / 8, opts.width / 8);

    let t0 = Instant::now();
    let encoder = wan_t5::Encoder::open(gpu, model_dir)?;
    let cond = encoder.encode(gpu, &opts.prompt)?;
    let uncond = encoder.encode(gpu, &opts.negative)?;
    encoder.destroy(gpu);
    log(format!("text encoded in {:.1} s", t0.elapsed().as_secs_f64()));

    let dit = Dit::open(gpu, model_dir)?;
    let noise = gaussian_noise(opts.seed, LATENT_CHANNELS * lf * lh * lw);
    let guidance = opts.guidance;
    let steps = opts.steps;
    let mut step = 0usize;
    let t1 = Instant::now();
    let latent = wan_sample::sample(noise, steps, opts.shift, opts.solver, |x, sigma| {
        let t = sigma * 1000.0;
        let v_cond = dit.predict(gpu, x, (lf, lh, lw), t, &cond.states)?;
        let v_uncond = dit.predict(gpu, x, (lf, lh, lw), t, &uncond.states)?;
        step += 1;
        log(format!("step {step}/{steps} (sigma {sigma:.3}) at {:.1} s", t1.elapsed().as_secs_f64()));
        Ok(v_uncond.iter().zip(&v_cond).map(|(u, c)| u + guidance * (c - u)).collect())
    })?;
    dit.destroy(gpu);

    let t2 = Instant::now();
    let vae = Vae::open(gpu, model_dir)?;
    let video = vae.decode(gpu, &latent, lf, lh, lw)?;
    vae.destroy(gpu);
    log(format!("decoded {} frames in {:.1} s", video.frames, t2.elapsed().as_secs_f64()));
    Ok(video)
}

/// Writes `video` as an AV1 MP4 at `fps`, with `title` in the metadata.
pub fn write_mp4(video: &Video, fps: u32, path: &Path, title: &str) -> Result<()> {
    let (w, h) = (video.width, video.height);
    let plane = w * h;
    let mut encoder = VideoEncoder::new(w as u32, h as u32, fps, EncodeTuning::default())?;
    for f in 0..video.frames {
        let mut rgba = Vec::with_capacity(plane * 4);
        for p in 0..plane {
            for c in 0..3 {
                let v = video.rgb[(c * video.frames + f) * plane + p];
                rgba.push(((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
            }
            rgba.push(255);
        }
        encoder.push(&Frame { width: w as u32, height: h as u32, rgba })?;
    }
    let encoded = encoder.finish()?;
    let meta = Metadata { title: title.to_string(), description: String::new(), tags: Vec::new() };
    mux_mp4(path, &encoded, &meta)
}
