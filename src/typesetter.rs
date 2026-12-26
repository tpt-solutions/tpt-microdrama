//! Subtitles: karaoke word timing, layout through tpt-text, and glyph
//! rasterisation onto RGBA frames.
//!
//! Layout and shaping come from `tpt-text`. Rasterisation is done here: each
//! glyph outline is flattened to line segments, filled with 4x4 supersampling
//! under the nonzero winding rule, and the coverage mask is cached per glyph.

use std::collections::HashMap;
use std::sync::Arc;

use tpt_text::font::FontFace;
use tpt_text::layout::{layout_paragraph_with, Align, LayoutOptions, ParagraphLayout};
use tpt_text::outline::PathSegment;
use tpt_text::{FontRegistry, Fx, TextStyle};

use crate::error::{Error, Result};
use crate::frame::Frame;
use crate::script::{Line, FRAME_HEIGHT, FRAME_WIDTH};

/// Colour of words that have not been sung yet.
pub const TEXT_RGB: [u8; 3] = [255, 255, 255];
/// Colour of the word being sung now.
pub const ACTIVE_RGB: [u8; 3] = [255, 214, 10];
/// Shadow colour drawn under every glyph for legibility.
pub const SHADOW_RGB: [u8; 3] = [0, 0, 0];

/// Font size in pixels for subtitles.
pub const FONT_SIZE_PX: f32 = 64.0;
/// Horizontal margin on each side.
pub const SIDE_MARGIN_PX: u32 = 80;
/// Distance from the bottom edge to the last line's baseline area.
pub const BOTTOM_MARGIN_PX: u32 = 360;

/// Supersampling grid per axis. 4 gives 16 coverage levels per pixel.
const SUBSAMPLES: u32 = 4;
/// Curve flattening steps per quadratic or cubic segment.
const CURVE_STEPS: u32 = 8;

/// A word and its karaoke time window, in seconds from the clip start.
#[derive(Debug, Clone, PartialEq)]
pub struct WordTiming {
    /// Byte offset of the word in the line text.
    pub byte_start: usize,
    /// The word itself.
    pub text: String,
    /// When the word starts being sung.
    pub start_s: f32,
    /// When the word stops being sung.
    pub end_s: f32,
}

/// Splits a line into words and spreads its time window over them in
/// proportion to character count, so longer words take longer.
pub fn karaoke_timings(line: &Line) -> Vec<WordTiming> {
    let words: Vec<(usize, &str)> = word_spans(&line.text);
    let weights: Vec<f32> = words
        .iter()
        .map(|(_, w)| w.chars().count() as f32)
        .collect();
    let total: f32 = weights.iter().sum();
    let span = line.end_s - line.start_s;
    let mut t = line.start_s;
    let mut out = Vec::with_capacity(words.len());
    for ((byte_start, word), weight) in words.iter().zip(weights) {
        let dur = if total > 0.0 {
            span * weight / total
        } else {
            span / words.len() as f32
        };
        out.push(WordTiming {
            byte_start: *byte_start,
            text: (*word).to_string(),
            start_s: t,
            end_s: t + dur,
        });
        t += dur;
    }
    // Absorb floating-point drift so the last word ends exactly on the line.
    if let Some(last) = out.last_mut() {
        last.end_s = line.end_s;
    }
    out
}

/// Index of the word being sung at time `t`, if any.
pub fn active_word(words: &[WordTiming], t: f32) -> Option<usize> {
    words.iter().position(|w| t >= w.start_s && t < w.end_s)
}

/// Byte offset and text of each whitespace-separated word.
fn word_spans(text: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let mut start = None;
    for (i, c) in text.char_indices() {
        match (c.is_whitespace(), start) {
            (false, None) => start = Some(i),
            (true, Some(s)) => {
                out.push((s, &text[s..i]));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        out.push((s, &text[s..]));
    }
    out
}

/// A coverage mask for one glyph, positioned relative to the glyph origin.
#[derive(Debug)]
struct Mask {
    x0: i32,
    y0: i32,
    width: u32,
    height: u32,
    alpha: Vec<u8>,
}

/// Lays out and draws subtitle lines.
pub struct SubtitleRenderer {
    registry: FontRegistry,
    style: TextStyle,
    masks: HashMap<(usize, u32, i32), Option<Arc<Mask>>>,
    max_width: Fx,
}

impl SubtitleRenderer {
    /// Loads the font from bytes (TTF or OTF) and prepares the style.
    pub fn new(font_bytes: Vec<u8>) -> Result<Self> {
        let registry = FontRegistry::new();
        let face = registry
            .load_font(font_bytes, 0)
            .map_err(|e| Error::Font(format!("{e:?}")))?;
        let style = TextStyle::new(face.family().to_string(), Fx::from_f32(FONT_SIZE_PX));
        let max_width = Fx::from_f32((FRAME_WIDTH - 2 * SIDE_MARGIN_PX) as f32);
        Ok(Self {
            registry,
            style,
            masks: HashMap::new(),
            max_width,
        })
    }

    /// Lays out a subtitle line, centred and wrapped to the frame width.
    pub fn layout(&self, text: &str) -> Result<ParagraphLayout> {
        let options = LayoutOptions::default().align(Align::Center);
        layout_paragraph_with(
            &self.registry,
            text,
            &self.style,
            &[],
            self.max_width,
            &options,
        )
        .map_err(|e| Error::Font(format!("layout failed: {e:?}")))
    }

    /// Draws one laid-out line onto `frame`. The word at `active` is drawn in
    /// the highlight colour; the others in the base colour.
    pub fn draw(
        &mut self,
        frame: &mut Frame,
        layout: &ParagraphLayout,
        words: &[WordTiming],
        active: Option<usize>,
    ) {
        let block_top =
            FRAME_HEIGHT as f32 - BOTTOM_MARGIN_PX as f32 - layout.total_height.to_f32();
        let word_starts: Vec<usize> = words.iter().map(|w| w.byte_start).collect();

        // Shadow pass first, then the glyphs themselves.
        for pass in [true, false] {
            for line in &layout.lines {
                let baseline = block_top + line.baseline_y.to_f32();
                // The layout is centred inside the box that starts at the side margin.
                let mut run_x = SIDE_MARGIN_PX as f32 + line.x_offset.to_f32();
                for run in &line.runs {
                    let font = Arc::clone(&run.font);
                    let size = run.style.size;
                    let mut cursor = run_x;
                    for glyph in &run.glyphs {
                        let word_index = word_of(&word_starts, glyph.cluster_index);
                        let colour = match (word_index, active) {
                            (Some(w), Some(a)) if w == a => ACTIVE_RGB,
                            _ => TEXT_RGB,
                        };
                        let gx = cursor + glyph.x_offset.to_f32();
                        let gy = baseline + glyph.y_offset.to_f32();
                        if let Some(mask) = self.mask_for(&font, glyph.glyph_id, size) {
                            if pass {
                                blit(frame, &mask, gx + 4.0, gy + 4.0, SHADOW_RGB, 160);
                            } else {
                                blit(frame, &mask, gx, gy, colour, 255);
                            }
                        }
                        cursor += glyph.x_advance.to_f32();
                    }
                    run_x = cursor;
                }
            }
        }
    }

    fn mask_for(&mut self, font: &Arc<FontFace>, glyph_id: u32, size: Fx) -> Option<Arc<Mask>> {
        let key = (Arc::as_ptr(font) as usize, glyph_id, size.to_raw());
        if let Some(cached) = self.masks.get(&key) {
            return cached.clone();
        }
        let segments = font.glyph_outline(glyph_id, size);
        let mask = rasterize(&segments).map(Arc::new);
        self.masks.insert(key, mask.clone());
        mask
    }
}

/// The index of the word containing byte `byte`.
fn word_of(word_starts: &[usize], byte: usize) -> Option<usize> {
    let idx = word_starts.partition_point(|&s| s <= byte);
    if idx == 0 {
        None
    } else {
        Some(idx - 1)
    }
}

fn blit(frame: &mut Frame, mask: &Mask, origin_x: f32, origin_y: f32, rgb: [u8; 3], opacity: u8) {
    let bx = origin_x.round() as i64 + i64::from(mask.x0);
    let by = origin_y.round() as i64 + i64::from(mask.y0);
    for my in 0..mask.height {
        for mx in 0..mask.width {
            let a = mask.alpha[(my * mask.width + mx) as usize];
            if a == 0 {
                continue;
            }
            let alpha = (u32::from(a) * u32::from(opacity) / 255) as u8;
            frame.blend(bx + i64::from(mx), by + i64::from(my), rgb, alpha);
        }
    }
}

/// Flattens and fills a glyph outline. Returns `None` for empty glyphs such
/// as spaces.
fn rasterize(segments: &[PathSegment]) -> Option<Mask> {
    let edges = flatten(segments);
    if edges.is_empty() {
        return None;
    }
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for e in &edges {
        for (x, y) in [(e.x0, e.y0), (e.x1, e.y1)] {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
    }
    let x0 = min_x.floor() as i32 - 1;
    let y0 = min_y.floor() as i32 - 1;
    let width = (max_x.ceil() as i32 + 1 - x0).max(1) as u32;
    let height = (max_y.ceil() as i32 + 1 - y0).max(1) as u32;

    let sub = SUBSAMPLES as f32;
    let samples = SUBSAMPLES * SUBSAMPLES;
    let mut alpha = vec![0u8; (width * height) as usize];
    let mut crossings: Vec<(f32, i32)> = Vec::new();
    for py in 0..height {
        let mut counts = vec![0u32; width as usize];
        for sy_i in 0..SUBSAMPLES {
            let sy = y0 as f32 + py as f32 + (sy_i as f32 + 0.5) / sub;
            crossings.clear();
            for e in &edges {
                let (ya, yb) = (e.y0.min(e.y1), e.y0.max(e.y1));
                if sy < ya || sy >= yb || e.y0 == e.y1 {
                    continue;
                }
                let t = (sy - e.y0) / (e.y1 - e.y0);
                let x = e.x0 + t * (e.x1 - e.x0);
                crossings.push((x, e.dir));
            }
            crossings.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            let total: i32 = crossings.iter().map(|c| c.1).sum();
            // For each sample column, winding = sum of directions of crossings
            // strictly to its right.
            let mut ci = 0usize;
            let mut right_sum = total;
            for (px, count) in counts.iter_mut().enumerate() {
                for sx_i in 0..SUBSAMPLES {
                    let sx = x0 as f32 + px as f32 + (sx_i as f32 + 0.5) / sub;
                    while ci < crossings.len() && crossings[ci].0 <= sx {
                        right_sum -= crossings[ci].1;
                        ci += 1;
                    }
                    if right_sum != 0 {
                        *count += 1;
                    }
                }
            }
        }
        for (px, count) in counts.iter().enumerate() {
            alpha[(py * width) as usize + px] = (count * 255 / samples) as u8;
        }
    }
    Some(Mask {
        x0,
        y0,
        width,
        height,
        alpha,
    })
}

#[derive(Debug, Clone, Copy)]
struct Edge {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    /// +1 for an edge going down, -1 for up. Used for winding.
    dir: i32,
}

fn flatten(segments: &[PathSegment]) -> Vec<Edge> {
    let mut edges = Vec::new();
    let mut start = (0.0f32, 0.0f32);
    let mut cur = (0.0f32, 0.0f32);
    let push = |a: (f32, f32), b: (f32, f32), edges: &mut Vec<Edge>| {
        if a.1 == b.1 {
            return;
        }
        let dir = if b.1 > a.1 { 1 } else { -1 };
        edges.push(Edge {
            x0: a.0,
            y0: a.1,
            x1: b.0,
            y1: b.1,
            dir,
        });
    };
    for seg in segments {
        match *seg {
            PathSegment::MoveTo(x, y) => {
                start = (x.to_f32(), y.to_f32());
                cur = start;
            }
            PathSegment::LineTo(x, y) => {
                let next = (x.to_f32(), y.to_f32());
                push(cur, next, &mut edges);
                cur = next;
            }
            PathSegment::QuadTo(cx, cy, x, y) => {
                let c = (cx.to_f32(), cy.to_f32());
                let end = (x.to_f32(), y.to_f32());
                let mut prev = cur;
                for i in 1..=CURVE_STEPS {
                    let t = i as f32 / CURVE_STEPS as f32;
                    let mt = 1.0 - t;
                    let p = (
                        mt * mt * cur.0 + 2.0 * mt * t * c.0 + t * t * end.0,
                        mt * mt * cur.1 + 2.0 * mt * t * c.1 + t * t * end.1,
                    );
                    push(prev, p, &mut edges);
                    prev = p;
                }
                cur = end;
            }
            PathSegment::CubicTo(c1x, c1y, c2x, c2y, x, y) => {
                let c1 = (c1x.to_f32(), c1y.to_f32());
                let c2 = (c2x.to_f32(), c2y.to_f32());
                let end = (x.to_f32(), y.to_f32());
                let mut prev = cur;
                for i in 1..=CURVE_STEPS {
                    let t = i as f32 / CURVE_STEPS as f32;
                    let mt = 1.0 - t;
                    let p = (
                        mt * mt * mt * cur.0
                            + 3.0 * mt * mt * t * c1.0
                            + 3.0 * mt * t * t * c2.0
                            + t * t * t * end.0,
                        mt * mt * mt * cur.1
                            + 3.0 * mt * mt * t * c1.1
                            + 3.0 * mt * t * t * c2.1
                            + t * t * t * end.1,
                    );
                    push(prev, p, &mut edges);
                    prev = p;
                }
                cur = end;
            }
            PathSegment::Close => {
                push(cur, start, &mut edges);
                cur = start;
            }
        }
    }
    // Close any contour the font left open.
    push(cur, start, &mut edges);
    edges
}

#[cfg(test)]
mod tests {
    use super::*;
    use tpt_text::Fx;

    fn line(text: &str, start: f32, end: f32) -> Line {
        Line {
            speaker: None,
            text: text.to_string(),
            start_s: start,
            end_s: end,
        }
    }

    #[test]
    fn word_spans_handles_runs_of_whitespace() {
        let spans = word_spans("  hi  there ");
        assert_eq!(spans, vec![(2, "hi"), (6, "there")]);
    }

    #[test]
    fn karaoke_windows_cover_the_line_without_gaps() {
        let words = karaoke_timings(&line("a bbbb cc", 1.0, 4.0));
        assert_eq!(words.len(), 3);
        assert!((words[0].start_s - 1.0).abs() < 1e-6);
        for pair in words.windows(2) {
            assert!((pair[0].end_s - pair[1].start_s).abs() < 1e-5);
        }
        assert!((words[2].end_s - 4.0).abs() < 1e-6);
        // Longer words get longer windows.
        assert!(words[1].end_s - words[1].start_s > words[0].end_s - words[0].start_s);
    }

    #[test]
    fn active_word_follows_time() {
        let words = karaoke_timings(&line("one two", 0.0, 2.0));
        assert_eq!(active_word(&words, 0.1), Some(0));
        assert_eq!(active_word(&words, 1.9), Some(1));
        assert_eq!(active_word(&words, 2.0), None);
    }

    #[test]
    fn word_of_maps_bytes_to_words() {
        let starts = vec![0, 4, 9];
        assert_eq!(word_of(&starts, 0), Some(0));
        assert_eq!(word_of(&starts, 5), Some(1));
        assert_eq!(word_of(&starts, 12), Some(2));
    }

    #[test]
    fn rasterize_square_has_full_interior_coverage() {
        // A 10x10 square in layout units, drawn clockwise.
        let f = |v: i32| Fx::from_int(v);
        let segs = vec![
            PathSegment::MoveTo(f(0), f(0)),
            PathSegment::LineTo(f(10), f(0)),
            PathSegment::LineTo(f(10), f(10)),
            PathSegment::LineTo(f(0), f(10)),
            PathSegment::Close,
        ];
        let mask = rasterize(&segs).expect("square has coverage");
        let at = |x: i32, y: i32| {
            let mx = x - mask.x0;
            let my = y - mask.y0;
            mask.alpha[(my as u32 * mask.width + mx as u32) as usize]
        };
        assert_eq!(at(5, 5), 255);
        assert_eq!(at(-1, -1), 0);
    }

    const FONT: &[u8] = include_bytes!("../assets/fonts/NotoSans-Regular.ttf");

    /// 64-bit FNV-1a, enough to detect any change in the rendered bytes.
    fn fnv1a(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    }

    /// Renders the sample subtitle with the middle word active.
    fn render_sample() -> Frame {
        let l = line("The last train already left.", 0.2, 1.8);
        let words = karaoke_timings(&l);
        let mut renderer = SubtitleRenderer::new(FONT.to_vec()).unwrap();
        let layout = renderer.layout(&l.text).unwrap();
        let mut frame = Frame::solid(FRAME_WIDTH, FRAME_HEIGHT, [0, 0, 0]);
        renderer.draw(&mut frame, &layout, &words, active_word(&words, 1.0));
        frame
    }

    /// Golden test: the subtitle frame is compared against a hash of a known-good
    /// render. Changing the font, sizes, colours, or rasteriser changes the hash;
    /// update [`GOLDEN_HASH`] only after checking the new frame by eye.
    const GOLDEN_HASH: u64 = 0x6c81_edf5_80dd_1d20;

    #[test]
    fn subtitle_frame_matches_golden_hash() {
        let frame = render_sample();
        let got = fnv1a(&frame.rgba);
        assert_eq!(
            got, GOLDEN_HASH,
            "subtitle render changed; new hash is {got:#018x}"
        );
    }

    #[test]
    fn subtitle_block_is_horizontally_centred() {
        let frame = render_sample();
        let w = frame.width as usize;
        let mut sum = 0f64;
        let mut count = 0f64;
        for y in 0..frame.height as usize {
            for x in 0..w {
                let i = (y * w + x) * 4;
                // The background is black and the shadow is black, so any
                // non-black pixel is text, including the highlighted word.
                if frame.rgba[i] | frame.rgba[i + 1] | frame.rgba[i + 2] != 0 {
                    sum += x as f64;
                    count += 1.0;
                }
            }
        }
        assert!(count > 0.0, "no white text pixels were drawn");
        let centre = sum / count;
        assert!(
            (centre - f64::from(FRAME_WIDTH) / 2.0).abs() < 40.0,
            "text centroid at x={centre:.1}"
        );
    }
}
