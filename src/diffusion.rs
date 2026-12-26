//! Frame generation.
//!
//! The real generator (SD 1.5 + AnimateDiff + IP-Adapter on custom WGSL
//! shaders) is Phase 3 and is not built yet. [`StableDiffusionGenerator`] is
//! a stub that reports that honestly. [`PlaceholderGenerator`] produces
//! moving gradient frames so the rest of the pipeline (subtitles, grading,
//! encoding, muxing) can run end to end before diffusion exists.

use crate::error::{Error, Result};
use crate::frame::Frame;
use crate::script::{Character, Clip};

/// What a generator needs to produce one clip.
#[derive(Debug, Clone, Copy)]
pub struct ClipRequest<'a> {
    /// The clip from the script.
    pub clip: &'a Clip,
    /// Position of the clip in the episode.
    pub index: usize,
    /// Number of frames to produce.
    pub frames: u32,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Frames per second.
    pub fps: u32,
    /// Characters from the script.
    pub characters: &'a [Character],
}

/// Produces the frames for one clip.
///
/// Frames are streamed through `sink` one at a time so an episode never has
/// to fit in memory.
pub trait ClipGenerator {
    /// Short name for logs.
    fn name(&self) -> &'static str;

    /// Generates `req.frames` frames in order and passes each to `sink`.
    fn generate(
        &mut self,
        req: &ClipRequest<'_>,
        sink: &mut dyn FnMut(Frame) -> Result<()>,
    ) -> Result<()>;
}

/// Moving gradient frames. Not diffusion output; for pipeline testing only.
#[derive(Debug, Default)]
pub struct PlaceholderGenerator;

impl ClipGenerator for PlaceholderGenerator {
    fn name(&self) -> &'static str {
        "placeholder (gradient, no diffusion)"
    }

    fn generate(
        &mut self,
        req: &ClipRequest<'_>,
        sink: &mut dyn FnMut(Frame) -> Result<()>,
    ) -> Result<()> {
        let hue_base = (req.index as u32).wrapping_mul(67);
        for f in 0..req.frames {
            let mut frame = Frame::solid(req.width, req.height, [0, 0, 0]);
            let phase = (f * 255 / req.frames.max(1)) as u8;
            for (y, row) in frame
                .rgba
                .chunks_exact_mut(req.width as usize * 4)
                .enumerate()
            {
                let shade = (y as u32 * 255 / req.height.max(1)) as u8;
                let r = shade.wrapping_add(phase);
                let g = 255 - shade;
                let b = ((hue_base % 256) as u8).wrapping_add(phase / 2);
                for px in row.chunks_exact_mut(4) {
                    px.copy_from_slice(&[r, g, b, 255]);
                }
            }
            sink(frame)?;
        }
        Ok(())
    }
}

/// Stub for the diffusion engine. Always returns [`Error::NotImplemented`].
#[derive(Debug, Default)]
pub struct StableDiffusionGenerator;

impl ClipGenerator for StableDiffusionGenerator {
    fn name(&self) -> &'static str {
        "stable diffusion (not implemented)"
    }

    fn generate(
        &mut self,
        _req: &ClipRequest<'_>,
        _sink: &mut dyn FnMut(Frame) -> Result<()>,
    ) -> Result<()> {
        Err(Error::NotImplemented(
            "diffusion engine (Phase 3); use --placeholder for pipeline tests",
        ))
    }
}
