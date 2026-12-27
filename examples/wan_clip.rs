//! Renders a short clip with Wan2.1 T2V 1.3B on the Vulkan GPU and writes it as an AV1 MP4.
//!
//! Usage:
//!     cargo run --release --example wan_clip -- "<prompt>" <out.mp4> [options]
//!
//! Options (defaults in brackets):
//!     --frames N     frames, 4k + 1 [81]
//!     --width W      width, multiple of 16 [368]
//!     --height H     height, multiple of 16 [640]
//!     --steps N      sampler steps [50]
//!     --guidance G   classifier-free guidance scale [6]
//!     --seed S       noise seed [1]
//!     --fps F        frame rate [16]
//!     --negative T   negative prompt [empty]
//!     --solver S     euler or unipc [unipc]
//!     --shift S      flow time shift [8]
//!
//! Prints each stage's time and the peak device memory. The model is read from
//! `models/wan2.1-t2v-1.3b` in the project directory.

use std::path::{Path, PathBuf};
use std::time::Instant;

use tpt_microdrama::gpu::Gpu;
use tpt_microdrama::wan_pipeline::{generate, write_mp4, ClipOptions};
use tpt_microdrama::wan_sample::Solver;
use tpt_microdrama::{Error, Result};

fn usage() -> ! {
    eprintln!(
        "usage: wan_clip <prompt> <out.mp4> [--frames N] [--width W] [--height H] [--steps N] \
         [--guidance G] [--seed S] [--fps F] [--negative T] [--solver euler|unipc] [--shift S]"
    );
    std::process::exit(2);
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        usage();
    }
    let prompt = args[0].clone();
    let out = PathBuf::from(&args[1]);
    let mut opts = ClipOptions {
        prompt,
        negative: String::new(),
        frames: 81,
        width: 368,
        height: 640,
        steps: 50,
        guidance: 6.0,
        seed: 1,
        fps: 16,
        solver: Solver::UniPc,
        shift: 8.0,
    };
    let mut i = 2;
    while i < args.len() {
        let flag = args[i].as_str();
        let value = args.get(i + 1).cloned().unwrap_or_else(|| usage());
        let num = |v: &str| -> Result<usize> {
            v.parse().map_err(|_| Error::Model(format!("{flag} must be a whole number, got '{v}'")))
        };
        match flag {
            "--frames" => opts.frames = num(&value)?,
            "--width" => opts.width = num(&value)?,
            "--height" => opts.height = num(&value)?,
            "--steps" => opts.steps = num(&value)?,
            "--fps" => opts.fps = num(&value)? as u32,
            "--seed" => opts.seed = num(&value)? as u64,
            "--guidance" => {
                opts.guidance = value
                    .parse()
                    .map_err(|_| Error::Model(format!("--guidance must be a number, got '{value}'")))?
            }
            "--negative" => opts.negative = value.clone(),
            "--shift" => opts.shift = value.parse().map_err(|_| Error::Model(format!("--shift must be a number, got '{value}'")))?,
            "--solver" => {
                opts.solver = Solver::parse(&value)
                    .ok_or_else(|| Error::Model(format!("--solver must be euler or unipc, got '{value}'")))?
            }
            _ => usage(),
        }
        i += 2;
    }

    let model_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models").join("wan2.1-t2v-1.3b");
    let gpu = Gpu::open()?;
    eprintln!("GPU: {}", gpu.device_name);
    let t0 = Instant::now();
    let video = generate(&gpu, &model_dir, &opts, &mut |line| eprintln!("{line}"))?;
    let (_, peak) = gpu.device_bytes();
    eprintln!(
        "{} frames at {}x{} in {:.1} s; peak device memory {:.2} GiB",
        video.frames,
        video.width,
        video.height,
        t0.elapsed().as_secs_f64(),
        peak as f64 / (1u64 << 30) as f64
    );

    let t1 = Instant::now();
    write_mp4(&video, opts.fps, &out, &opts.prompt)?;
    eprintln!("encoded and wrote {} in {:.1} s", out.display(), t1.elapsed().as_secs_f64());
    Ok(())
}
