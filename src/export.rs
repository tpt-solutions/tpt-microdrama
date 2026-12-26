//! Export: AV1 encoding through `tpt-kinetix-av1` (tuned rav1e), and MP4
//! muxing through `tpt-kinetix-mux` with an `av01` sample entry.
//!
//! The encoder runs on the CPU. The RTX 3050 has no hardware AV1 encoder.

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use tpt_kinetix_av1::{Av1Encoder, Av1EncoderConfig};
use tpt_kinetix_core::{
    codec::{CodecId, MediaType},
    frame::VideoFrame,
    packet::Packet,
    pixel_format::PixelFormat,
    stream::StreamInfo,
    timestamp::Timestamp,
};
use tpt_kinetix_mux::{Mp4Writer, WriterOptions};

use crate::error::{Error, Result};
use crate::frame::Frame;

/// Encoder knobs. The defaults are the values the benchmarks favour; see the
/// README for measured numbers.
#[derive(Debug, Clone, Copy)]
pub struct EncodeTuning {
    /// rav1e speed preset, 0 (slowest, best) to 10 (fastest).
    pub speed: u8,
    /// Constant-quality quantizer, 0 (lossless) to 255.
    pub quantizer: u8,
    /// Worker threads. 0 lets rav1e use every core.
    pub threads: usize,
    /// Tile columns. Tiles encode in parallel; 8x4 was fastest on the test box.
    pub tile_cols: usize,
    /// Tile rows.
    pub tile_rows: usize,
}

impl Default for EncodeTuning {
    fn default() -> Self {
        Self {
            speed: 6,
            quantizer: 100,
            threads: 0,
            tile_cols: 8,
            tile_rows: 4,
        }
    }
}

/// Container metadata written into the MP4.
#[derive(Debug, Clone, Default)]
pub struct Metadata {
    /// Title (`©nam`).
    pub title: String,
    /// Description (`©des`).
    pub description: String,
    /// Tags, joined with commas into `©cmt`.
    pub tags: Vec<String>,
}

/// Streams frames into an AV1 encoder and collects the packets.
pub struct VideoEncoder {
    encoder: Av1Encoder,
    width: u32,
    height: u32,
    fps: u32,
    next_frame: i64,
    packets: Vec<Packet>,
}

/// The finished encode, ready to mux.
pub struct EncodedVideo {
    /// Packets in decode order, temporal delimiters removed.
    pub packets: Vec<Packet>,
    /// The `av1C` box payload.
    pub av1c: Vec<u8>,
    /// Frames per second.
    pub fps: u32,
    /// Frame width.
    pub width: u32,
    /// Frame height.
    pub height: u32,
}

impl VideoEncoder {
    /// Starts an encode of `width` x `height` at `fps`.
    pub fn new(width: u32, height: u32, fps: u32, tuning: EncodeTuning) -> Result<Self> {
        if width % 2 != 0 || height % 2 != 0 {
            return Err(Error::Encode("width and height must be even".into()));
        }
        let config = Av1EncoderConfig {
            width,
            height,
            bitrate: 0,
            quantizer: tuning.quantizer,
            speed: tuning.speed,
            keyframe_interval: u64::from(fps) * 2,
            tile_cols: tuning.tile_cols,
            tile_rows: tuning.tile_rows,
            threads: tuning.threads,
        };
        let encoder = Av1Encoder::new(&config).map_err(|e| Error::Encode(format!("{e:#}")))?;
        Ok(Self {
            encoder,
            width,
            height,
            fps,
            next_frame: 0,
            packets: Vec::new(),
        })
    }

    /// Encodes one RGBA frame.
    pub fn push(&mut self, frame: &Frame) -> Result<()> {
        if frame.width != self.width || frame.height != self.height {
            return Err(Error::Encode(format!(
                "frame is {}x{}, encoder expects {}x{}",
                frame.width, frame.height, self.width, self.height
            )));
        }
        let ts = Timestamp::new(self.next_frame, (1, self.fps));
        let video = VideoFrame {
            pts: ts,
            dts: ts,
            data: frame.to_yuv420(),
            width: self.width,
            height: self.height,
            pixel_format: PixelFormat::Yuv420p,
            is_key_frame: self.next_frame == 0,
        };
        self.next_frame += 1;
        if let Some(packet) = self
            .encoder
            .encode_frame(&video)
            .map_err(|e| Error::Encode(format!("{e:#}")))?
        {
            self.packets.push(packet);
        }
        Ok(())
    }

    /// Flushes the encoder and returns the packets ready for muxing.
    pub fn finish(mut self) -> Result<EncodedVideo> {
        let rest = self
            .encoder
            .flush()
            .map_err(|e| Error::Encode(format!("{e:#}")))?;
        self.packets.extend(rest);
        // Decode order is the order rav1e emitted packets in. Sort by
        // presentation only for the caller's information; mux in decode order.
        let mut packets = Vec::with_capacity(self.packets.len());
        let mut av1c = None;
        for mut p in self.packets {
            let obus = split_obus(&p.data)?;
            let mut kept = Vec::with_capacity(p.data.len());
            for obu in &obus {
                match obu.kind {
                    // Temporal delimiters are not stored in MP4 samples.
                    2 => {}
                    1 => {
                        if av1c.is_none() {
                            av1c = Some(build_av1c(obu.bytes));
                        }
                        kept.extend_from_slice(obu.bytes);
                    }
                    _ => kept.extend_from_slice(obu.bytes),
                }
            }
            p.data = kept;
            packets.push(p);
        }
        let av1c = av1c.ok_or_else(|| Error::Encode("no sequence header in output".into()))?;
        Ok(EncodedVideo {
            packets,
            av1c,
            fps: self.fps,
            width: self.width,
            height: self.height,
        })
    }
}

/// One OBU: its type and its full bytes (header, optional size field, payload).
struct Obu<'a> {
    kind: u8,
    bytes: &'a [u8],
}

/// Splits a low-overhead bitstream (every OBU carries a size field) into OBUs.
fn split_obus(data: &[u8]) -> Result<Vec<Obu<'_>>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let header = data[pos];
        let kind = (header >> 3) & 0x0F;
        let has_ext = header & 0x04 != 0;
        let has_size = header & 0x02 != 0;
        if !has_size {
            return Err(Error::Encode(
                "OBU without size field in low-overhead stream".into(),
            ));
        }
        let mut p = pos + 1 + usize::from(has_ext);
        let (size, len) = read_leb128(&data[p.min(data.len())..])
            .ok_or_else(|| Error::Encode("truncated OBU size".into()))?;
        p += len;
        let end = p
            .checked_add(size as usize)
            .filter(|&e| e <= data.len())
            .ok_or_else(|| Error::Encode("OBU runs past packet end".into()))?;
        out.push(Obu {
            kind,
            bytes: &data[pos..end],
        });
        pos = end;
    }
    Ok(out)
}

/// Reads an unsigned LEB128 value. Returns the value and bytes used.
fn read_leb128(data: &[u8]) -> Option<(u64, usize)> {
    let mut value = 0u64;
    for (i, &b) in data.iter().take(8).enumerate() {
        value |= u64::from(b & 0x7F) << (7 * i);
        if b & 0x80 == 0 {
            return Some((value, i + 1));
        }
    }
    None
}

/// Builds the `av1C` payload: the 4-byte header, then the sequence header OBU.
///
/// Profile 0 (8-bit 4:2:0), level 5.1 (index 13), which covers 1080x1920 at
/// up to 60 fps. The level and profile fields are advisory; the sequence
/// header inside the stream is authoritative.
fn build_av1c(seq_header_obu: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + seq_header_obu.len());
    out.push(0x81); // marker = 1, version = 1
    out.push(13); // seq_profile = 0 (bits 7-5), seq_level_idx_0 = 13
    out.push(0x0C); // tier 0, 8-bit, 4:2:0 (subsampling_x = y = 1)
    out.push(0x00); // no initial presentation delay
    out.extend_from_slice(seq_header_obu);
    out
}

/// Writes the episode MP4 with an `av01` track and metadata.
pub fn mux_mp4(path: &Path, video: &EncodedVideo, meta: &Metadata) -> Result<()> {
    let mut info = StreamInfo::new(0, CodecId::Av1, video.fps);
    info.media_type = MediaType::Video;
    info.width = video.width;
    info.height = video.height;
    info.extradata = video.av1c.clone();
    info.duration = video.packets.len() as u64;

    let opts = WriterOptions {
        user_data: Some(build_udta(meta)),
        ..WriterOptions::default()
    };
    let file = BufWriter::new(File::create(path)?);
    let mut writer = Mp4Writer::new(file, &[info], opts).map_err(|e| Error::Mux(e.to_string()))?;
    for (i, p) in video.packets.iter().enumerate() {
        // Decode order index drives DTS; the rav1e frame number is PTS.
        let mut sample = p.clone();
        sample.dts = Timestamp::new(i as i64, (1, video.fps));
        writer
            .write_packet_with_duration(&sample, Some(1))
            .map_err(|e| Error::Mux(e.to_string()))?;
    }
    writer.finish().map_err(|e| Error::Mux(e.to_string()))?;
    Ok(())
}

/// Builds a `udta` box with QuickTime-style text atoms.
fn build_udta(meta: &Metadata) -> Vec<u8> {
    let mut children = Vec::new();
    push_text_atom(&mut children, *b"\xA9nam", &meta.title);
    push_text_atom(&mut children, *b"\xA9des", &meta.description);
    if !meta.tags.is_empty() {
        push_text_atom(&mut children, *b"\xA9cmt", &meta.tags.join(", "));
    }
    let mut udta = Vec::with_capacity(8 + children.len());
    udta.extend_from_slice(&((8 + children.len()) as u32).to_be_bytes());
    udta.extend_from_slice(b"udta");
    udta.extend_from_slice(&children);
    udta
}

fn push_text_atom(out: &mut Vec<u8>, kind: [u8; 4], text: &str) {
    if text.is_empty() {
        return;
    }
    let body_len = 4 + text.len();
    out.extend_from_slice(&((8 + body_len) as u32).to_be_bytes());
    out.extend_from_slice(&kind);
    out.extend_from_slice(&(text.len() as u16).to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes()); // language: unspecified
    out.extend_from_slice(text.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leb128_round_trip() {
        assert_eq!(read_leb128(&[0x05]), Some((5, 1)));
        assert_eq!(read_leb128(&[0x80, 0x01]), Some((128, 2)));
        assert_eq!(read_leb128(&[0x80]), None);
    }

    #[test]
    fn split_obus_reads_sizes_and_types() {
        // Temporal delimiter (type 2, size 0), then padding (type 15, size 2).
        let data = [0x12, 0x00, 0x7A, 0x02, 0xAA, 0xBB];
        let obus = split_obus(&data).unwrap();
        assert_eq!(obus.len(), 2);
        assert_eq!(obus[0].kind, 2);
        assert_eq!(obus[1].kind, 15);
        assert_eq!(obus[1].bytes.len(), 4);
    }

    #[test]
    fn av1c_starts_with_marker_byte() {
        let c = build_av1c(&[0x0A, 0x00]);
        assert_eq!(c[0], 0x81);
        assert_eq!(&c[4..], &[0x0A, 0x00]);
    }

    #[test]
    fn udta_contains_title_atom() {
        let udta = build_udta(&Metadata {
            title: "Ep 1".into(),
            ..Metadata::default()
        });
        assert_eq!(&udta[4..8], b"udta");
        assert!(udta.windows(4).any(|w| w == b"\xA9nam"));
    }
}
