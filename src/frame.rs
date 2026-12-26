//! RGBA frames and conversion to the YUV 4:2:0 the AV1 encoder takes.

/// An RGBA8 frame, row-major, 4 bytes per pixel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// `width * height * 4` bytes.
    pub rgba: Vec<u8>,
}

impl Frame {
    /// A frame filled with one opaque colour.
    pub fn solid(width: u32, height: u32, rgb: [u8; 3]) -> Self {
        let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
        for _ in 0..(width as usize * height as usize) {
            rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
        }
        Self {
            width,
            height,
            rgba,
        }
    }

    /// Bytes this frame occupies.
    pub fn byte_len(&self) -> u64 {
        self.rgba.len() as u64
    }

    /// Alpha-blends `rgb` with coverage `alpha` (0 to 255) onto pixel `(x, y)`.
    /// Pixels outside the frame are ignored.
    pub fn blend(&mut self, x: i64, y: i64, rgb: [u8; 3], alpha: u8) {
        if x < 0 || y < 0 || x >= i64::from(self.width) || y >= i64::from(self.height) {
            return;
        }
        let i = (y as usize * self.width as usize + x as usize) * 4;
        let a = u32::from(alpha);
        let inv = 255 - a;
        for c in 0..3 {
            let dst = u32::from(self.rgba[i + c]);
            let src = u32::from(rgb[c]);
            self.rgba[i + c] = ((src * a + dst * inv + 127) / 255) as u8;
        }
        self.rgba[i + 3] = 255;
    }

    /// Converts to planar YUV 4:2:0 (Y, then U, then V), BT.709 limited range.
    ///
    /// Width and height must be even. The returned buffer has the layout
    /// `Av1Encoder::encode_frame` expects.
    pub fn to_yuv420(&self) -> Vec<u8> {
        let w = self.width as usize;
        let h = self.height as usize;
        let mut out = vec![0u8; w * h + 2 * (w / 2) * (h / 2)];
        let (y_plane, chroma) = out.split_at_mut(w * h);
        let (u_plane, v_plane) = chroma.split_at_mut((w / 2) * (h / 2));

        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                let (r, g, b) = (
                    f32::from(self.rgba[i]),
                    f32::from(self.rgba[i + 1]),
                    f32::from(self.rgba[i + 2]),
                );
                let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                y_plane[y * w + x] = (16.0 + 219.0 * luma / 255.0).round() as u8;
            }
        }

        for cy in 0..h / 2 {
            for cx in 0..w / 2 {
                let (mut sr, mut sg, mut sb) = (0.0f32, 0.0f32, 0.0f32);
                for dy in 0..2 {
                    for dx in 0..2 {
                        let i = ((cy * 2 + dy) * w + (cx * 2 + dx)) * 4;
                        sr += f32::from(self.rgba[i]);
                        sg += f32::from(self.rgba[i + 1]);
                        sb += f32::from(self.rgba[i + 2]);
                    }
                }
                let (r, g, b) = (sr / 4.0, sg / 4.0, sb / 4.0);
                let cb = -0.1146 * r - 0.3854 * g + 0.5 * b;
                let cr = 0.5 * r - 0.4542 * g - 0.0458 * b;
                let idx = cy * (w / 2) + cx;
                u_plane[idx] = (128.0 + 224.0 * cb / 255.0).round().clamp(0.0, 255.0) as u8;
                v_plane[idx] = (128.0 + 224.0 * cr / 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn black_and_white_map_to_limited_range_luma() {
        let black = Frame::solid(2, 2, [0, 0, 0]).to_yuv420();
        assert!(black[..4].iter().all(|&y| y == 16));
        let white = Frame::solid(2, 2, [255, 255, 255]).to_yuv420();
        assert!(white[..4].iter().all(|&y| y == 235));
        // Neutral grey has neutral chroma.
        let grey = Frame::solid(2, 2, [128, 128, 128]).to_yuv420();
        assert_eq!(grey[4], 128);
        assert_eq!(grey[5], 128);
    }

    #[test]
    fn yuv_layout_length() {
        let f = Frame::solid(1080, 1920, [10, 20, 30]);
        assert_eq!(f.to_yuv420().len(), 1080 * 1920 * 3 / 2);
    }

    #[test]
    fn blend_full_coverage_replaces_and_out_of_bounds_is_ignored() {
        let mut f = Frame::solid(2, 2, [0, 0, 0]);
        f.blend(1, 1, [200, 100, 50], 255);
        assert_eq!(&f.rgba[12..16], &[200, 100, 50, 255]);
        f.blend(-1, 0, [255, 255, 255], 255);
        f.blend(5, 5, [255, 255, 255], 255);
        assert_eq!(&f.rgba[0..4], &[0, 0, 0, 255]);
    }
}
