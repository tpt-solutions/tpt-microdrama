//! Audio: load voiceover and music WAV files, duck the music under the
//! voiceover, and write the mix.
//!
//! Decoding uses `tpt-av-cadence-wav`. Only 48 kHz input is accepted: there is
//! no resampler yet, so other rates fail with a clear error instead of
//! playing at the wrong speed. AAC is excluded for licensing and is never
//! accepted.

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use tpt_av_cadence_core::Encoder;
use tpt_av_cadence_core::{Decoder, SampleFormat};
use tpt_av_cadence_wav::{WavDecoder, WavEncoder};

use crate::error::{Error, Result};

/// The only sample rate the mixer accepts.
pub const MIX_SAMPLE_RATE: u32 = 48_000;
/// Duck analysis block: 10 ms at 48 kHz.
const DUCK_BLOCK: usize = 480;
/// Music level before ducking.
pub const MUSIC_GAIN: f32 = 0.25;
/// How far music drops under full voiceover, 0 (none) to 1 (silence).
pub const DUCK_DEPTH: f32 = 0.7;

/// Decoded audio, interleaved `f32` in `[-1, 1]`.
#[derive(Debug, Clone)]
pub struct Audio {
    /// Channels per frame.
    pub channels: u16,
    /// Interleaved samples.
    pub samples: Vec<f32>,
}

impl Audio {
    /// Frames (samples per channel).
    pub fn frames(&self) -> usize {
        self.samples.len() / usize::from(self.channels.max(1))
    }
}

/// Decodes a WAV file. Fails unless it is 48 kHz.
pub fn load_wav(path: &Path) -> Result<Audio> {
    let file = File::open(path)?;
    let mut dec = WavDecoder::open(Box::new(file))
        .map_err(|e| Error::Audio(format!("{}: {e}", path.display())))?;
    let info = dec.info().clone();
    if info.sample_rate != MIX_SAMPLE_RATE {
        return Err(Error::Audio(format!(
            "{}: {} Hz; the mixer needs {MIX_SAMPLE_RATE} Hz (no resampler yet)",
            path.display(),
            info.sample_rate
        )));
    }
    let channels = info.channels.max(1);
    let mut samples = Vec::new();
    let mut buf = vec![0f32; usize::from(channels) * 4096];
    loop {
        let frames = dec
            .decode(&mut buf)
            .map_err(|e| Error::Audio(format!("{}: {e}", path.display())))?;
        if frames == 0 {
            break;
        }
        samples.extend_from_slice(&buf[..frames * usize::from(channels)]);
    }
    Ok(Audio { channels, samples })
}

/// Mixes one clip into stereo, `frames` frames long.
///
/// The voiceover plays at full level. The music plays at [`MUSIC_GAIN`],
/// ducked by [`DUCK_DEPTH`] wherever the voiceover is loud. Shorter inputs
/// are padded with silence and longer ones are cut.
pub fn mix_clip(voice: Option<&Audio>, music: Option<&Audio>, frames: usize) -> Vec<f32> {
    let envelope = voice.map(|v| duck_envelope(v, frames)).unwrap_or_default();
    let mut out = vec![0f32; frames * 2];
    for f in 0..frames {
        let mut l = 0.0f32;
        let mut r = 0.0f32;
        if let Some(v) = voice {
            let (vl, vr) = frame_stereo(v, f);
            l += vl;
            r += vr;
        }
        if let Some(m) = music {
            let duck = 1.0 - DUCK_DEPTH * envelope.get(f / DUCK_BLOCK).copied().unwrap_or(0.0);
            let (ml, mr) = frame_stereo(m, f);
            l += ml * MUSIC_GAIN * duck;
            r += mr * MUSIC_GAIN * duck;
        }
        out[f * 2] = l.clamp(-1.0, 1.0);
        out[f * 2 + 1] = r.clamp(-1.0, 1.0);
    }
    out
}

/// Per-block voiceover loudness, 0 to 1, from RMS scaled so speech reads as 1.
fn duck_envelope(voice: &Audio, frames: usize) -> Vec<f32> {
    let blocks = frames.div_ceil(DUCK_BLOCK);
    let mut env = Vec::with_capacity(blocks);
    for b in 0..blocks {
        let start = b * DUCK_BLOCK;
        let end = (start + DUCK_BLOCK).min(frames);
        let mut acc = 0.0f32;
        for f in start..end {
            let (l, r) = frame_stereo(voice, f);
            acc += (l * l + r * r) * 0.5;
        }
        let rms = (acc / (end - start).max(1) as f32).sqrt();
        env.push((rms * 4.0).min(1.0));
    }
    // Smooth so music does not pump on every syllable.
    let mut prev = 0.0f32;
    for e in env.iter_mut() {
        let k = if *e > prev { 0.6 } else { 0.1 };
        prev += (*e - prev) * k;
        *e = prev;
    }
    env
}

/// The stereo sample at frame `f`, with silence past the end and mono
/// copied to both channels.
fn frame_stereo(a: &Audio, f: usize) -> (f32, f32) {
    let ch = usize::from(a.channels);
    let base = f * ch;
    if base + ch > a.samples.len() {
        return (0.0, 0.0);
    }
    if ch == 1 {
        (a.samples[base], a.samples[base])
    } else {
        (a.samples[base], a.samples[base + 1])
    }
}

/// Writes interleaved stereo `f32` samples to a 32-bit float WAV file.
pub fn write_wav(path: &Path, stereo: &[f32]) -> Result<()> {
    let file = BufWriter::new(File::create(path)?);
    let mut enc = WavEncoder::new(file, MIX_SAMPLE_RATE, 2, SampleFormat::Float32)
        .map_err(|e| Error::Audio(e.to_string()))?;
    enc.encode(stereo)
        .map_err(|e| Error::Audio(e.to_string()))?;
    enc.finish().map_err(|e| Error::Audio(e.to_string()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn constant(channels: u16, frames: usize, v: f32) -> Audio {
        Audio {
            channels,
            samples: vec![v; frames * usize::from(channels)],
        }
    }

    #[test]
    fn music_alone_is_scaled_by_music_gain() {
        let music = constant(2, 100, 0.8);
        let out = mix_clip(None, Some(&music), 100);
        assert!((out[0] - 0.8 * MUSIC_GAIN).abs() < 1e-6);
    }

    #[test]
    fn loud_voice_ducks_music() {
        // Quiet enough that the sum never clips, so the comparison is exact.
        let voice = constant(1, 4800, 0.3);
        let music = constant(2, 4800, 0.8);
        let ducked = mix_clip(Some(&voice), Some(&music), 4800);
        let music_only = mix_clip(None, Some(&music), 4800);
        // Late in the clip the voice is steady, so the music is ducked.
        let late = 4000 * 2;
        let music_part = ducked[late] - 0.3;
        assert!(music_part < music_only[late] * 0.9);
    }

    #[test]
    fn output_is_padded_and_clamped() {
        let voice = constant(1, 10, 2.0);
        let out = mix_clip(Some(&voice), None, 20);
        assert_eq!(out.len(), 40);
        assert!(out.iter().all(|v| (-1.0..=1.0).contains(v)));
        assert_eq!(out[30], 0.0);
    }
}
