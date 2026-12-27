//! Renders one still image with FLUX.2 klein 4B on the Vulkan GPU.
//!
//! Usage:
//!     cargo run --release --example flux2_still -- "<prompt>" <width> <height> <steps> <seed> <out.png>
//!
//! The model works on multiples of 16, so the image is rendered at the next such size and the
//! centre is cropped to the requested size. Prints the time and the peak device memory.

use std::path::{Path, PathBuf};
use std::time::Instant;

use tpt_microdrama::flux2_pipeline::{gaussian_noise, Model};
use tpt_microdrama::gpu::{Gpu, Ops};
use tpt_microdrama::{png, Error, Result};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 6 {
        eprintln!("usage: flux2_still <prompt> <width> <height> <steps> <seed> <out.png>");
        std::process::exit(2);
    }
    let parse = |s: &str, what: &str| -> Result<usize> {
        s.parse().map_err(|_| Error::Model(format!("{what} must be a whole number, got '{s}'")))
    };
    let prompt = &args[0];
    let (width, height) = (parse(&args[1], "width")?, parse(&args[2], "height")?);
    let steps = parse(&args[3], "steps")?;
    let seed: u64 = args[4].parse().map_err(|_| Error::Model(format!("seed must be a whole number, got '{}'", args[4])))?;
    let out = PathBuf::from(&args[5]);

    let (rw, rh) = (width.div_ceil(16) * 16, height.div_ceil(16) * 16);
    let model_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models").join("flux2-klein-4b");
    let gpu = Gpu::open()?;
    eprintln!("GPU: {}", gpu.device_name);
    let ops = Ops::new(&gpu)?;
    let model = Model::open(&model_dir)?;
    let noise = gaussian_noise(seed, (rh / 16) * (rw / 16) * 128);

    let t0 = Instant::now();
    let img = model.generate(&gpu, &ops, prompt, &noise, rh, rw, steps)?;
    let (_, peak) = gpu.device_bytes();
    eprintln!(
        "{rw}x{rh} rendered in {:.1} s with {steps} steps; peak device memory {:.2} GiB",
        t0.elapsed().as_secs_f64(),
        peak as f64 / (1u64 << 30) as f64
    );

    let (oy, ox) = ((rh - height) / 2, (rw - width) / 2);
    let mut rgb = vec![0u8; width * height * 3];
    for y in 0..height {
        for x in 0..width {
            for c in 0..3 {
                let v = img[(c * rh + oy + y) * rw + ox + x];
                rgb[(y * width + x) * 3 + c] = ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    png::write_rgb(&out, width as u32, height as u32, &rgb).map_err(|e| Error::Model(format!("writing {}: {e}", out.display())))?;
    eprintln!("wrote {}", out.display());
    Ok(())
}
