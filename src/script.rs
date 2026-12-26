//! The `script.yaml` format and its validation.
//!
//! Output is fixed at 1080x1920 (9:16 vertical) per the spec.

use std::path::PathBuf;

use serde::Deserialize;

use crate::error::{Error, Result};

/// Output width in pixels.
pub const FRAME_WIDTH: u32 = 1080;
/// Output height in pixels.
pub const FRAME_HEIGHT: u32 = 1920;
/// Longest clip accepted, in seconds. Diffusion clips are about 2 s.
pub const MAX_CLIP_SECONDS: f32 = 60.0;

/// A whole episode.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Script {
    /// Episode title, written into the MP4 metadata.
    pub title: String,
    /// Episode description, written into the MP4 metadata.
    #[serde(default)]
    pub description: String,
    /// Tags for YouTube, written into the MP4 metadata.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Frames per second, 1 to 60.
    #[serde(default = "default_fps")]
    pub fps: u32,
    /// TrueType/OpenType font for subtitles. Required when any clip has dialogue.
    #[serde(default)]
    pub font: Option<PathBuf>,
    /// Characters, used for identity conditioning once diffusion lands.
    #[serde(default)]
    pub characters: Vec<Character>,
    /// Clips in playback order.
    pub clips: Vec<Clip>,
}

/// A recurring character.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Character {
    /// Name used in dialogue `speaker` fields.
    pub name: String,
    /// Visual description used in prompts.
    pub description: String,
    /// Optional reference image for identity conditioning.
    #[serde(default)]
    pub reference_image: Option<PathBuf>,
}

/// One generated clip.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Clip {
    /// Unique id, used in logs and file names.
    pub id: String,
    /// Scene prompt for the generator.
    pub prompt: String,
    /// Clip length in seconds, greater than 0 and at most 60.
    #[serde(default = "default_clip_seconds")]
    pub duration_s: f32,
    /// Subtitle lines, timed relative to the clip start.
    #[serde(default)]
    pub dialogue: Vec<Line>,
    /// Voiceover audio for this clip: WAV, FLAC, MP3, Opus or Vorbis, any sample rate.
    #[serde(default)]
    pub voiceover: Option<PathBuf>,
    /// Background music audio for this clip, same formats as `voiceover`.
    #[serde(default)]
    pub music: Option<PathBuf>,
    /// Ambient sound effects for this clip, same formats. Layered under the
    /// voiceover at a lower level than the music.
    #[serde(default)]
    pub sfx: Option<PathBuf>,
    /// 3D LUT in `.cube` format applied to this clip.
    #[serde(default)]
    pub lut: Option<PathBuf>,
}

/// One subtitle line.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Line {
    /// Speaker name, if any.
    #[serde(default)]
    pub speaker: Option<String>,
    /// Text shown on screen.
    pub text: String,
    /// Start time in seconds from the clip start.
    pub start_s: f32,
    /// End time in seconds from the clip start.
    pub end_s: f32,
}

fn default_fps() -> u32 {
    30
}

fn default_clip_seconds() -> f32 {
    2.0
}

impl Script {
    /// Parses and validates a script from YAML text.
    pub fn from_yaml(text: &str) -> Result<Self> {
        let script: Script = serde_yaml_ng::from_str(text)?;
        script.validate()?;
        Ok(script)
    }

    /// Checks every rule the renderer depends on.
    pub fn validate(&self) -> Result<()> {
        if self.title.trim().is_empty() {
            return Err(invalid("title must not be empty"));
        }
        if !(1..=60).contains(&self.fps) {
            return Err(invalid(format!("fps must be 1 to 60, got {}", self.fps)));
        }
        if self.clips.is_empty() {
            return Err(invalid("at least one clip is required"));
        }
        let mut seen = std::collections::HashSet::new();
        for clip in &self.clips {
            if clip.id.trim().is_empty() {
                return Err(invalid("clip id must not be empty"));
            }
            if !seen.insert(clip.id.as_str()) {
                return Err(invalid(format!("duplicate clip id '{}'", clip.id)));
            }
            if !(clip.duration_s > 0.0 && clip.duration_s <= MAX_CLIP_SECONDS) {
                return Err(invalid(format!(
                    "clip '{}': duration_s must be >0 and <= {MAX_CLIP_SECONDS}",
                    clip.id
                )));
            }
            for line in &clip.dialogue {
                if line.text.trim().is_empty() {
                    return Err(invalid(format!("clip '{}': empty dialogue text", clip.id)));
                }
                if !(line.start_s >= 0.0 && line.start_s < line.end_s) {
                    return Err(invalid(format!(
                        "clip '{}': dialogue '{}' needs 0 <= start_s < end_s",
                        clip.id, line.text
                    )));
                }
                if line.end_s > clip.duration_s {
                    return Err(invalid(format!(
                        "clip '{}': dialogue '{}' ends after the clip",
                        clip.id, line.text
                    )));
                }
            }
            if !clip.dialogue.is_empty() && self.font.is_none() {
                return Err(invalid("a font is required when clips have dialogue"));
            }
        }
        Ok(())
    }

    /// Number of frames in a clip at this script's frame rate.
    pub fn clip_frames(&self, clip: &Clip) -> u32 {
        (clip.duration_s * self.fps as f32).round() as u32
    }

    /// Total frames in the episode.
    pub fn total_frames(&self) -> u64 {
        self.clips
            .iter()
            .map(|c| u64::from(self.clip_frames(c)))
            .sum()
    }
}

fn invalid(msg: impl Into<String>) -> Error {
    Error::InvalidScript(msg.into())
}
