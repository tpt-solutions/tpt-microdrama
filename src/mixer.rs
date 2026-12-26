//! Audio: load voiceover, music and SFX files, duck the music and SFX under
//! the voiceover, and write the mix.
//!
//! Input formats: WAV, FLAC, MP3, Opus (in Ogg) and Vorbis (in Ogg), decoded
//! with the `tpt-av-cadence-*` crates. Any sample rate is accepted and resampled
//! to [`MIX_SAMPLE_RATE`]. AAC is excluded for licensing and is rejected by
//! name, so a file that is really AAC gets a clear error.

use std::fs::File;
use std::io::{BufWriter, Cursor};
use std::path::Path;

use tpt_av_cadence_core::{Decoder, Encoder, FormatReader, SampleFormat};
use tpt_av_cadence_flac::FlacReader;
use tpt_av_cadence_mp3::Mp3Reader;
use tpt_av_cadence_opus::OggOpusReader;
use tpt_av_cadence_vorbis::VorbisFormatReader;
use tpt_av_cadence_wav::{WavEncoder, WavReader};

use crate::error::{Error, Result};
use crate::resample::resample;

/// The mixer's sample rate. Every input is resampled to this.
pub const MIX_SAMPLE_RATE: u32 = 48_000;
/// Duck analysis block: 10 ms at 48 kHz.
const DUCK_BLOCK: usize = 480;
/// Music level before ducking.
pub const MUSIC_GAIN: f32 = 0.25;
/// SFX level before ducking. Ambient layers sit below the music.
pub const SFX_GAIN: f32 = 0.2;
/// How far music drops under full voiceover, 0 (none) to 1 (silence).
pub const DUCK_DEPTH: f32 = 0.7;
/// SFX ducks at half the music's depth, so effects stay audible under speech.
const SFX_DUCK_DEPTH: f32 = DUCK_DEPTH * 0.5;

/// Decoded audio at [`MIX_SAMPLE_RATE`], interleaved `f32` in `[-1, 1]`.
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

/// Container and codec, found from the file's leading bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Wav,
    Flac,
    Mp3,
    Opus,
    Vorbis,
}

/// Reads a file, detects its format, decodes it, and resamples it to
/// [`MIX_SAMPLE_RATE`]. Mono input is kept mono; [`mix_clip`] copies it to both
/// stereo channels.
pub fn load_audio(path: &Path) -> Result<Audio> {
    let bytes = std::fs::read(path)?;
    let label = path.display().to_string();
    let kind = sniff(&bytes).map_err(|why| Error::Audio(format!("{label}: {why}")))?;
    let decoded = match kind {
        Kind::Wav => decode::<WavReader>(bytes),
        Kind::Flac => decode::<FlacReader>(bytes),
        Kind::Mp3 => decode::<Mp3Reader>(bytes),
        Kind::Opus => decode::<OggOpusReader>(bytes),
        Kind::Vorbis => decode::<VorbisFormatReader>(bytes),
    }
    .map_err(|e| Error::Audio(format!("{label}: {e}")))?;

    let samples = resample(
        &decoded.samples,
        usize::from(decoded.channels),
        decoded.sample_rate,
        MIX_SAMPLE_RATE,
    );
    Ok(Audio {
        channels: decoded.channels,
        samples,
    })
}

/// Identifies the format from the first bytes. AAC and other excluded or
/// unsupported formats return a reason.
fn sniff(b: &[u8]) -> std::result::Result<Kind, String> {
    if b.len() >= 12 && &b[0..4] == b"RIFF" && &b[8..12] == b"WAVE" {
        return Ok(Kind::Wav);
    }
    if b.starts_with(b"fLaC") {
        return Ok(Kind::Flac);
    }
    if b.starts_with(b"OggS") {
        let head = &b[..b.len().min(512)];
        if contains(head, b"OpusHead") {
            return Ok(Kind::Opus);
        }
        if contains(head, b"\x01vorbis") {
            return Ok(Kind::Vorbis);
        }
        return Err("Ogg stream is neither Opus nor Vorbis".into());
    }
    if b.starts_with(b"ID3") {
        return Ok(Kind::Mp3);
    }
    if b.len() >= 2 && b[0] == 0xFF {
        // ADTS AAC uses layer bits 00. Those are excluded; MP3 layers are non-zero.
        if (b[1] & 0xF6) == 0xF0 {
            return Err("ADTS AAC is excluded for licensing reasons".into());
        }
        if (b[1] & 0xE0) == 0xE0 && (b[1] >> 1) & 0x03 != 0 {
            return Ok(Kind::Mp3);
        }
    }
    if b.len() >= 8 && &b[4..8] == b"ftyp" {
        return Err("MP4/M4A (AAC) audio is excluded for licensing reasons; use WAV, FLAC, MP3, Opus or Vorbis".into());
    }
    Err("unrecognised audio format; use WAV, FLAC, MP3, Opus or Vorbis".into())
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

/// Decoded PCM before resampling.
struct Decoded {
    sample_rate: u32,
    channels: u16,
    samples: Vec<f32>,
}

/// Runs a format reader to the end of its stream.
fn decode<R: FormatReader>(bytes: Vec<u8>) -> std::result::Result<Decoded, String> {
    let mut reader = R::open(Box::new(Cursor::new(bytes))).map_err(|e| e.to_string())?;
    let info = reader.info().clone();
    let channels = info.channels.max(1);
    let ch = usize::from(channels);
    let mut samples = Vec::new();
    let mut buf = vec![0f32; ch * 4096];
    let dec: &mut dyn Decoder = reader.decoder();
    loop {
        let frames = dec.decode(&mut buf).map_err(|e| e.to_string())?;
        if frames == 0 {
            break;
        }
        samples.extend_from_slice(&buf[..frames * ch]);
    }
    Ok(Decoded {
        sample_rate: info.sample_rate,
        channels,
        samples,
    })
}

/// Mixes one clip into stereo, `frames` frames long.
///
/// The voiceover plays at full level. The music plays at [`MUSIC_GAIN`] and the
/// SFX at [`SFX_GAIN`]. Both are ducked wherever the voiceover is loud, the
/// music by [`DUCK_DEPTH`] and the SFX by half that. Shorter inputs are padded
/// with silence and longer ones are cut.
pub fn mix_clip(
    voice: Option<&Audio>,
    music: Option<&Audio>,
    sfx: Option<&Audio>,
    frames: usize,
) -> Vec<f32> {
    let envelope = voice.map(|v| duck_envelope(v, frames)).unwrap_or_default();
    let envelope_at = |f: usize| envelope.get(f / DUCK_BLOCK).copied().unwrap_or(0.0);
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
            let duck = 1.0 - DUCK_DEPTH * envelope_at(f);
            let (ml, mr) = frame_stereo(m, f);
            l += ml * MUSIC_GAIN * duck;
            r += mr * MUSIC_GAIN * duck;
        }
        if let Some(s) = sfx {
            let duck = 1.0 - SFX_DUCK_DEPTH * envelope_at(f);
            let (sl, sr) = frame_stereo(s, f);
            l += sl * SFX_GAIN * duck;
            r += sr * SFX_GAIN * duck;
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
        let out = mix_clip(None, Some(&music), None, 100);
        assert!((out[0] - 0.8 * MUSIC_GAIN).abs() < 1e-6);
    }

    #[test]
    fn sfx_alone_is_scaled_by_sfx_gain() {
        let sfx = constant(1, 100, 0.5);
        let out = mix_clip(None, None, Some(&sfx), 100);
        assert!((out[0] - 0.5 * SFX_GAIN).abs() < 1e-6);
    }

    #[test]
    fn loud_voice_ducks_music() {
        // Quiet enough that the sum never clips, so the comparison is exact.
        let voice = constant(1, 4800, 0.3);
        let music = constant(2, 4800, 0.8);
        let ducked = mix_clip(Some(&voice), Some(&music), None, 4800);
        let music_only = mix_clip(None, Some(&music), None, 4800);
        // Late in the clip the voice is steady, so the music is ducked.
        let late = 4000 * 2;
        let music_part = ducked[late] - 0.3;
        assert!(music_part < music_only[late] * 0.9);
    }

    #[test]
    fn sfx_ducks_less_than_music() {
        let voice = constant(1, 4800, 0.3);
        let music = constant(2, 4800, 0.8);
        let sfx = constant(2, 4800, 0.8);
        let late = 4000 * 2;
        let base_voice = mix_clip(Some(&voice), None, None, 4800)[late];
        let music_part = mix_clip(Some(&voice), Some(&music), None, 4800)[late] - base_voice;
        let sfx_part = mix_clip(Some(&voice), None, Some(&sfx), 4800)[late] - base_voice;
        // Relative to its unducked level, SFX keeps more of its level than music.
        let music_kept = music_part / (0.8 * MUSIC_GAIN);
        let sfx_kept = sfx_part / (0.8 * SFX_GAIN);
        assert!(sfx_kept > music_kept, "sfx {sfx_kept} music {music_kept}");
    }

    #[test]
    fn output_is_padded_and_clamped() {
        let voice = constant(1, 10, 2.0);
        let out = mix_clip(Some(&voice), None, None, 20);
        assert_eq!(out.len(), 40);
        assert!(out.iter().all(|v| (-1.0..=1.0).contains(v)));
        assert_eq!(out[30], 0.0);
    }

    #[test]
    fn sniff_recognises_supported_containers() {
        let mut wav = b"RIFF\0\0\0\0WAVE".to_vec();
        wav.extend_from_slice(&[0; 8]);
        assert_eq!(sniff(&wav), Ok(Kind::Wav));
        assert_eq!(sniff(b"fLaC\0\0\0\x22"), Ok(Kind::Flac));
        assert_eq!(sniff(b"ID3\x04\0\0"), Ok(Kind::Mp3));
        assert_eq!(sniff(&[0xFF, 0xFB, 0x90, 0x00]), Ok(Kind::Mp3));
        let mut opus = b"OggS".to_vec();
        opus.extend_from_slice(&[0; 20]);
        opus.extend_from_slice(b"OpusHead");
        assert_eq!(sniff(&opus), Ok(Kind::Opus));
    }

    #[test]
    fn sniff_rejects_aac() {
        let adts = sniff(&[0xFF, 0xF1, 0x50, 0x80]).unwrap_err();
        assert!(adts.contains("AAC"), "{adts}");
        let mp4 = sniff(b"\0\0\0\x20ftypM4A ").unwrap_err();
        assert!(mp4.contains("AAC"), "{mp4}");
    }
}
