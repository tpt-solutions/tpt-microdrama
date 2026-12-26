//! Windowed-sinc resampler for interleaved `f32` audio.
//!
//! Used to bring voiceover, music and SFX to the mixer's 48 kHz. When
//! downsampling, the kernel's cutoff drops below the new Nyquist and its width
//! grows, so aliasing is suppressed.

use std::f64::consts::PI;

/// Kernel half-width in output-rate zero crossings. Larger is sharper and slower.
const HALF_TAPS: f64 = 16.0;

/// Resamples interleaved audio from `from` Hz to `to` Hz.
///
/// Returns the input unchanged when the rates match. Output length is
/// `ceil(frames * to / from)`.
pub fn resample(input: &[f32], channels: usize, from: u32, to: u32) -> Vec<f32> {
    if from == to || channels == 0 || input.is_empty() {
        return input.to_vec();
    }
    let in_frames = input.len() / channels;
    let ratio = f64::from(to) / f64::from(from);
    // Integer maths so an exact ratio never rounds up by one frame.
    let out_frames = (in_frames as u64 * u64::from(to)).div_ceil(u64::from(from)) as usize;
    // Below 1 when downsampling: lower cutoff, wider kernel.
    let scale = ratio.min(1.0);
    let half = HALF_TAPS / scale;

    let mut out = vec![0f32; out_frames * channels];
    let mut weights: Vec<(usize, f64)> = Vec::with_capacity((2.0 * half) as usize + 4);
    for o in 0..out_frames {
        let t = o as f64 / ratio;
        weights.clear();
        let lo = (t - half).ceil().max(0.0) as usize;
        let hi = ((t + half).floor().max(0.0) as usize).min(in_frames - 1);
        let mut sum = 0.0f64;
        for k in lo..=hi {
            let x = k as f64 - t;
            let w = scale * sinc(scale * x) * hann(x / half);
            sum += w;
            weights.push((k, w));
        }
        // Normalise so a constant signal keeps its level at the edges too.
        if sum.abs() < 1e-12 {
            continue;
        }
        for c in 0..channels {
            let mut acc = 0.0f64;
            for &(k, w) in &weights {
                acc += f64::from(input[k * channels + c]) * w;
            }
            out[o * channels + c] = (acc / sum) as f32;
        }
    }
    out
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

/// Hann window over `x` in `[-1, 1]`, zero outside.
fn hann(x: f64) -> f64 {
    if x.abs() >= 1.0 {
        0.0
    } else {
        0.5 + 0.5 * (PI * x).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_rate_is_identity() {
        let input = vec![0.1, -0.2, 0.3, 0.4];
        assert_eq!(resample(&input, 2, 48_000, 48_000), input);
    }

    #[test]
    fn output_length_follows_ratio() {
        let input = vec![0.0f32; 44_100 * 2];
        let out = resample(&input, 2, 44_100, 48_000);
        assert_eq!(out.len(), 48_000 * 2);
    }

    #[test]
    fn constant_signal_keeps_its_level() {
        let input = vec![0.5f32; 4_410];
        let out = resample(&input, 1, 44_100, 48_000);
        // Away from the very first and last samples, the level is unchanged.
        for &v in &out[64..out.len() - 64] {
            assert!((v - 0.5).abs() < 1e-3, "got {v}");
        }
    }

    #[test]
    fn sine_keeps_frequency_and_amplitude() {
        let from = 44_100u32;
        let input: Vec<f32> = (0..from as usize)
            .map(|n| (2.0 * PI * 1_000.0 * n as f64 / f64::from(from)).sin() as f32)
            .collect();
        let out = resample(&input, 1, from, 48_000);
        let mid = &out[1_000..out.len() - 1_000];
        let peak = mid.iter().fold(0f32, |a, &v| a.max(v.abs()));
        assert!((peak - 1.0).abs() < 0.02, "peak {peak}");
        // A 1 kHz sine has 2000 zero crossings per second.
        let crossings = mid.windows(2).filter(|w| (w[0] < 0.0) != (w[1] < 0.0)).count();
        let secs = mid.len() as f64 / 48_000.0;
        let hz = crossings as f64 / secs / 2.0;
        assert!((hz - 1_000.0).abs() < 10.0, "measured {hz} Hz");
    }
}
