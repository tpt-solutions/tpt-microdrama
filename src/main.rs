//! Command-line entry point.
//!
//! ```text
//! tpt-microdrama check <script.yaml>
//! tpt-microdrama render <script.yaml> [--out FILE] [--placeholder] [encoder flags]
//! tpt-microdrama bench-encode [--frames N] [encoder flags]
//!
//! Encoder flags: --speed N  --quantizer N  --threads N  --tile-cols N  --tile-rows N
//! ```

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use tpt_microdrama::diffusion::{
    ClipGenerator, ClipRequest, PlaceholderGenerator, StableDiffusionGenerator,
};
use tpt_microdrama::export::{EncodeTuning, VideoEncoder};
use tpt_microdrama::pipeline::{render, RenderOptions};
use tpt_microdrama::script::{Clip, Script, FRAME_HEIGHT, FRAME_WIDTH};
use tpt_microdrama::{Error, Result};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("check") => cmd_check(&args[1..]),
        Some("render") => cmd_render(&args[1..]),
        Some("bench-encode") => cmd_bench(&args[1..]),
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

const USAGE: &str = "usage:
  tpt-microdrama check <script.yaml>
  tpt-microdrama render <script.yaml> [--out FILE] [--placeholder] [encoder flags]
  tpt-microdrama bench-encode [--frames N] [encoder flags]

encoder flags: --speed N --quantizer N --threads N --tile-cols N --tile-rows N";

fn cmd_check(args: &[String]) -> Result<()> {
    let path = args
        .first()
        .ok_or_else(|| Error::InvalidScript("check needs a script path".into()))?;
    let script = load_script(Path::new(path))?;
    println!(
        "ok: '{}', {} clip(s), {} frames at {} fps ({:.1} s)",
        script.title,
        script.clips.len(),
        script.total_frames(),
        script.fps,
        script.total_frames() as f64 / f64::from(script.fps)
    );
    Ok(())
}

fn cmd_render(args: &[String]) -> Result<()> {
    let path = args
        .first()
        .ok_or_else(|| Error::InvalidScript("render needs a script path".into()))?;
    let flags = Flags::parse(&args[1..])?;
    let script_path = PathBuf::from(path);
    let script = load_script(&script_path)?;
    let base_dir = script_path.parent().unwrap_or(Path::new(".")).to_path_buf();
    let out = flags
        .out
        .clone()
        .unwrap_or_else(|| PathBuf::from("output").join("episode_01.mp4"));
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir)?;
    }

    let mut generator: Box<dyn ClipGenerator> = if flags.placeholder {
        Box::new(PlaceholderGenerator)
    } else {
        Box::new(StableDiffusionGenerator)
    };
    eprintln!("generator: {}", generator.name());
    let report = render(
        &script,
        &base_dir,
        generator.as_mut(),
        &RenderOptions {
            out,
            tuning: flags.tuning,
        },
    )?;
    println!(
        "wrote {} ({} bytes, {} frames)\naudio mix: {}\nframe loop {:.1} s, encode {:.1} s",
        report.mp4_path.display(),
        report.mp4_bytes,
        report.frames,
        report.wav_path.display(),
        report.frame_loop_secs,
        report.encode_secs
    );
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<()> {
    let flags = Flags::parse(args)?;
    let frames = flags.frames.unwrap_or(30);
    let clip = Clip {
        id: "bench".into(),
        prompt: String::new(),
        duration_s: frames as f32 / 30.0,
        dialogue: Vec::new(),
        voiceover: None,
        music: None,
        sfx: None,
        lut: None,
    };
    let req = ClipRequest {
        clip: &clip,
        index: 0,
        frames,
        width: FRAME_WIDTH,
        height: FRAME_HEIGHT,
        fps: 30,
        characters: &[],
    };
    // Generate the content first so the timing covers encoding only.
    let mut content = Vec::with_capacity(frames as usize);
    PlaceholderGenerator.generate(&req, &mut |f| {
        content.push(f);
        Ok(())
    })?;

    let start = Instant::now();
    let mut enc = VideoEncoder::new(FRAME_WIDTH, FRAME_HEIGHT, 30, flags.tuning)?;
    for f in &content {
        enc.push(f)?;
    }
    enc.finish()?;
    let secs = start.elapsed().as_secs_f64();
    println!(
        "{}x{} {} frames: {:.2} s, {:.2} s/frame, {:.2} frames/s (speed {}, threads {}, tiles {}x{})",
        FRAME_WIDTH,
        FRAME_HEIGHT,
        frames,
        secs,
        secs / f64::from(frames),
        f64::from(frames) / secs,
        flags.tuning.speed,
        if flags.tuning.threads == 0 {
            "auto".to_string()
        } else {
            flags.tuning.threads.to_string()
        },
        flags.tuning.tile_cols,
        flags.tuning.tile_rows
    );
    Ok(())
}

fn load_script(path: &Path) -> Result<Script> {
    let text = std::fs::read_to_string(path)?;
    Script::from_yaml(&text)
}

/// Parsed command-line flags.
struct Flags {
    out: Option<PathBuf>,
    placeholder: bool,
    frames: Option<u32>,
    tuning: EncodeTuning,
}

impl Flags {
    fn parse(args: &[String]) -> Result<Self> {
        let mut flags = Flags {
            out: None,
            placeholder: false,
            frames: None,
            tuning: EncodeTuning::default(),
        };
        let mut it = args.iter();
        while let Some(arg) = it.next() {
            let mut value = || {
                it.next()
                    .cloned()
                    .ok_or_else(|| Error::InvalidScript(format!("{arg} needs a value")))
            };
            match arg.as_str() {
                "--out" => flags.out = Some(PathBuf::from(value()?)),
                "--placeholder" => flags.placeholder = true,
                "--frames" => flags.frames = Some(parse_num(&value()?, arg)?),
                "--speed" => flags.tuning.speed = parse_num(&value()?, arg)?,
                "--quantizer" => flags.tuning.quantizer = parse_num(&value()?, arg)?,
                "--threads" => flags.tuning.threads = parse_num(&value()?, arg)?,
                "--tile-cols" => flags.tuning.tile_cols = parse_num(&value()?, arg)?,
                "--tile-rows" => flags.tuning.tile_rows = parse_num(&value()?, arg)?,
                other => {
                    return Err(Error::InvalidScript(format!("unknown flag '{other}'")));
                }
            }
        }
        Ok(flags)
    }
}

fn parse_num<T: std::str::FromStr>(s: &str, flag: &str) -> Result<T> {
    s.parse()
        .map_err(|_| Error::InvalidScript(format!("{flag}: '{s}' is not a number")))
}
