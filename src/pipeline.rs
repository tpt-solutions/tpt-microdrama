//! The render state machine.
//!
//! Stages, in order:
//!
//! 1. Parse and validate the script.
//! 2. For each clip: generate frames, grade them (LUT), draw subtitles, and
//!    encode each frame as it is produced. Frames are never held all at once.
//! 3. Mix each clip's voiceover and music, and write the mix to a WAV file.
//! 4. Mux the video into an MP4 with metadata.
//!
//! Grading runs before subtitles so the subtitle colours are not shifted by
//! the LUT.
//!
//! Audio is written to a separate WAV, not muxed into the MP4. The spec
//! excludes AAC, and the audio codec for the MP4 is still undecided (see
//! todo.md).

use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::buffers::{BufferBudget, PingPong, VRAM_CEILING_BYTES};
use crate::colorist::Lut3d;
use crate::diffusion::{ClipGenerator, ClipRequest};
use crate::error::{Error, Result};
use crate::export::{mux_mp4, EncodeTuning, Metadata, VideoEncoder};
use crate::frame::Frame;
use crate::mixer::{load_audio, mix_clip, write_wav, Audio, MIX_SAMPLE_RATE};
use crate::script::{Script, FRAME_HEIGHT, FRAME_WIDTH};
use crate::typesetter::{active_word, karaoke_timings, SubtitleRenderer, WordTiming};

/// Options for one render.
#[derive(Debug, Clone)]
pub struct RenderOptions {
    /// Where to write the MP4. The mix WAV goes next to it.
    pub out: PathBuf,
    /// Encoder knobs.
    pub tuning: EncodeTuning,
}

/// What a render did, for logs and benchmarks.
#[derive(Debug, Clone)]
pub struct RenderReport {
    /// Generator used.
    pub generator: &'static str,
    /// Frames rendered.
    pub frames: u64,
    /// Seconds spent in the frame loop (generate, grade, subtitle, encode).
    pub frame_loop_secs: f64,
    /// Seconds spent encoding alone.
    pub encode_secs: f64,
    /// Bytes of the MP4.
    pub mp4_bytes: u64,
    /// Where the MP4 went.
    pub mp4_path: PathBuf,
    /// Where the audio mix went.
    pub wav_path: PathBuf,
}

/// Per-line subtitle state, laid out once per clip.
struct PreparedLine {
    layout: tpt_text::layout::ParagraphLayout,
    words: Vec<WordTiming>,
    start_s: f32,
    end_s: f32,
}

/// Renders a script to an MP4 and a mix WAV.
///
/// `base_dir` is the directory that relative asset paths in the script
/// (fonts, audio, LUTs) are resolved against.
pub fn render(
    script: &Script,
    base_dir: &Path,
    generator: &mut dyn ClipGenerator,
    opts: &RenderOptions,
) -> Result<RenderReport> {
    script.validate()?;
    let fps = script.fps;
    let mut budget = BufferBudget::new(VRAM_CEILING_BYTES);
    let frame_bytes = u64::from(FRAME_WIDTH) * u64::from(FRAME_HEIGHT) * 4;
    let mut buffers = PingPong::new(&mut budget, frame_bytes, || {
        Frame::solid(FRAME_WIDTH, FRAME_HEIGHT, [0, 0, 0])
    })?;

    let mut subtitles = match &script.font {
        Some(font) => {
            let bytes = std::fs::read(resolve(base_dir, font))?;
            Some(SubtitleRenderer::new(bytes)?)
        }
        None => None,
    };

    let mut encoder = VideoEncoder::new(FRAME_WIDTH, FRAME_HEIGHT, fps, opts.tuning)?;
    let mut mix: Vec<f32> = Vec::new();
    let mut total_frames = 0u64;
    let loop_start = Instant::now();
    let mut encode_time = 0.0f64;

    for (index, clip) in script.clips.iter().enumerate() {
        let frames = script.clip_frames(clip);
        let lut = match &clip.lut {
            Some(p) => Some(Lut3d::from_file(&resolve(base_dir, p))?),
            None => None,
        };

        // Lay out every dialogue line once for this clip.
        let mut prepared = Vec::with_capacity(clip.dialogue.len());
        if !clip.dialogue.is_empty() {
            let renderer = subtitles
                .as_ref()
                .ok_or_else(|| Error::InvalidScript("font missing for dialogue".into()))?;
            for line in &clip.dialogue {
                prepared.push(PreparedLine {
                    layout: renderer.layout(&line.text)?,
                    words: karaoke_timings(line),
                    start_s: line.start_s,
                    end_s: line.end_s,
                });
            }
        }

        let req = ClipRequest {
            clip,
            index,
            frames,
            width: FRAME_WIDTH,
            height: FRAME_HEIGHT,
            fps,
            characters: &script.characters,
        };

        let mut produced = 0u32;
        {
            let mut subs = subtitles.as_mut();
            let mut sink = |frame: Frame| -> Result<()> {
                *buffers.back_mut() = frame;
                let t = produced as f32 / fps as f32;
                let back = buffers.back_mut();
                if let Some(lut) = &lut {
                    lut.apply(back);
                }
                if let Some(renderer) = subs.as_deref_mut() {
                    for line in prepared.iter() {
                        if t >= line.start_s && t < line.end_s {
                            let active = active_word(&line.words, t);
                            renderer.draw(back, &line.layout, &line.words, active);
                        }
                    }
                }
                buffers.swap();
                let enc_start = Instant::now();
                encoder.push(buffers.front())?;
                encode_time += enc_start.elapsed().as_secs_f64();
                produced += 1;
                Ok(())
            };
            generator.generate(&req, &mut sink)?;
        }
        if produced != frames {
            return Err(Error::Encode(format!(
                "clip '{}': generator produced {produced} frames, expected {frames}",
                clip.id
            )));
        }
        total_frames += u64::from(frames);

        let voice = match &clip.voiceover {
            Some(p) => Some(load_clip_audio(base_dir, p)?),
            None => None,
        };
        let music = match &clip.music {
            Some(p) => Some(load_clip_audio(base_dir, p)?),
            None => None,
        };
        let sfx = match &clip.sfx {
            Some(p) => Some(load_clip_audio(base_dir, p)?),
            None => None,
        };
        let audio_frames =
            (u64::from(frames) * u64::from(MIX_SAMPLE_RATE) / u64::from(fps)) as usize;
        mix.extend(mix_clip(
            voice.as_ref(),
            music.as_ref(),
            sfx.as_ref(),
            audio_frames,
        ));
    }
    let frame_loop_secs = loop_start.elapsed().as_secs_f64();

    let video = encoder.finish()?;
    buffers.release(&mut budget);

    let wav_path = opts.out.with_extension("wav");
    write_wav(&wav_path, &mix)?;

    mux_mp4(
        &opts.out,
        &video,
        &Metadata {
            title: script.title.clone(),
            description: script.description.clone(),
            tags: script.tags.clone(),
        },
    )?;
    let mp4_bytes = std::fs::metadata(&opts.out)?.len();

    Ok(RenderReport {
        generator: generator.name(),
        frames: total_frames,
        frame_loop_secs,
        encode_secs: encode_time,
        mp4_bytes,
        mp4_path: opts.out.clone(),
        wav_path,
    })
}

fn load_clip_audio(base_dir: &Path, rel: &Path) -> Result<Audio> {
    load_audio(&resolve(base_dir, rel))
}

fn resolve(base_dir: &Path, p: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}
