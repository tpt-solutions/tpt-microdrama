//! Colour grading with 3D LUTs in Adobe/IRIDAS `.cube` format.
//!
//! The LUT is applied on the CPU with trilinear interpolation. The GPU path
//! (spec section 4.2) comes with the GPU pipeline.

use std::path::Path;

use crate::error::{Error, Result};
use crate::frame::Frame;

/// A 3D LUT with `size^3` RGB entries, red varying fastest.
#[derive(Debug, Clone)]
pub struct Lut3d {
    size: usize,
    domain_min: [f32; 3],
    domain_max: [f32; 3],
    table: Vec<[f32; 3]>,
}

impl Lut3d {
    /// Reads a `.cube` file from disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Self::parse(&text)
    }

    /// Parses `.cube` text.
    pub fn parse(text: &str) -> Result<Self> {
        let mut size = None;
        let mut domain_min = [0.0f32; 3];
        let mut domain_max = [1.0f32; 3];
        let mut table = Vec::new();

        for raw in text.lines() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let key = parts.next().unwrap_or("");
            match key {
                "TITLE" => {}
                "LUT_3D_SIZE" => {
                    let n: usize = parse_one(parts.next(), "LUT_3D_SIZE")?;
                    if !(2..=256).contains(&n) {
                        return Err(Error::Lut(format!("LUT_3D_SIZE {n} out of range 2..=256")));
                    }
                    size = Some(n);
                }
                "DOMAIN_MIN" => domain_min = parse_three(parts)?,
                "DOMAIN_MAX" => domain_max = parse_three(parts)?,
                "LUT_1D_SIZE" => {
                    return Err(Error::Lut("1D LUTs are not supported".into()));
                }
                _ => {
                    // A data row: three floats.
                    let row = parse_three(line.split_whitespace())?;
                    table.push(row);
                }
            }
        }

        let size = size.ok_or_else(|| Error::Lut("missing LUT_3D_SIZE".into()))?;
        if table.len() != size * size * size {
            return Err(Error::Lut(format!(
                "expected {} rows for size {size}, found {}",
                size * size * size,
                table.len()
            )));
        }
        Ok(Self {
            size,
            domain_min,
            domain_max,
            table,
        })
    }

    /// Applies the LUT to every pixel of `frame` in place.
    pub fn apply(&self, frame: &mut Frame) {
        for px in frame.rgba.chunks_exact_mut(4) {
            let rgb = self.map([
                f32::from(px[0]) / 255.0,
                f32::from(px[1]) / 255.0,
                f32::from(px[2]) / 255.0,
            ]);
            for c in 0..3 {
                px[c] = (rgb[c] * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    /// Maps one RGB colour (0 to 1) through the LUT with trilinear interpolation.
    pub fn map(&self, rgb: [f32; 3]) -> [f32; 3] {
        let n = self.size;
        let max_index = (n - 1) as f32;
        let mut coords = [0f32; 3];
        for c in 0..3 {
            let span = self.domain_max[c] - self.domain_min[c];
            let t = if span.abs() < f32::EPSILON {
                0.0
            } else {
                (rgb[c] - self.domain_min[c]) / span
            };
            coords[c] = (t.clamp(0.0, 1.0)) * max_index;
        }
        let base = [
            (coords[0].floor() as usize).min(n - 2),
            (coords[1].floor() as usize).min(n - 2),
            (coords[2].floor() as usize).min(n - 2),
        ];
        let frac = [
            coords[0] - base[0] as f32,
            coords[1] - base[1] as f32,
            coords[2] - base[2] as f32,
        ];

        let mut out = [0f32; 3];
        for dz in 0..2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    let w = (if dx == 1 { frac[0] } else { 1.0 - frac[0] })
                        * (if dy == 1 { frac[1] } else { 1.0 - frac[1] })
                        * (if dz == 1 { frac[2] } else { 1.0 - frac[2] });
                    if w == 0.0 {
                        continue;
                    }
                    // `.cube` stores red fastest, then green, then blue.
                    let idx = (base[2] + dz) * n * n + (base[1] + dy) * n + (base[0] + dx);
                    let v = self.table[idx];
                    for c in 0..3 {
                        out[c] += w * v[c];
                    }
                }
            }
        }
        out
    }
}

fn parse_one<T: std::str::FromStr>(tok: Option<&str>, what: &str) -> Result<T> {
    tok.and_then(|t| t.parse::<T>().ok())
        .ok_or_else(|| Error::Lut(format!("bad value for {what}")))
}

fn parse_three<'a>(mut parts: impl Iterator<Item = &'a str>) -> Result<[f32; 3]> {
    let mut out = [0f32; 3];
    for v in out.iter_mut() {
        *v = parse_one(parts.next(), "RGB triple")?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_cube(n: usize) -> String {
        let mut s = format!("LUT_3D_SIZE {n}\n");
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    let v = |i: usize| i as f32 / (n - 1) as f32;
                    s.push_str(&format!("{} {} {}\n", v(r), v(g), v(b)));
                }
            }
        }
        s
    }

    #[test]
    fn identity_lut_leaves_pixels_unchanged_within_rounding() {
        let lut = Lut3d::parse(&identity_cube(17)).unwrap();
        let mut frame = Frame::solid(2, 2, [12, 130, 250]);
        let before = frame.clone();
        lut.apply(&mut frame);
        for (a, b) in frame.rgba.iter().zip(before.rgba.iter()) {
            assert!((i32::from(*a) - i32::from(*b)).abs() <= 1);
        }
    }

    #[test]
    fn rejects_wrong_row_count() {
        let text = "LUT_3D_SIZE 2\n0 0 0\n1 1 1\n";
        assert!(Lut3d::parse(text).is_err());
    }

    #[test]
    fn all_white_lut_maps_everything_to_white() {
        let n = 2;
        let mut s = format!("LUT_3D_SIZE {n}\n");
        for _ in 0..n * n * n {
            s.push_str("1 1 1\n");
        }
        // All-white table: every input maps to white.
        let lut = Lut3d::parse(&s).unwrap();
        let out = lut.map([0.2, 0.5, 0.9]);
        assert!(out.iter().all(|&v| (v - 1.0).abs() < 1e-6));
    }
}
