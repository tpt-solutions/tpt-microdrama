//! The Wan2.1 flow-matching sampler: the shifted schedule and the Euler loop.
//!
//! Wan's 1.3B text-to-video model uses a static time shift (the official card recommends
//! `sample_shift = 8`), unlike FLUX.2's resolution-dependent shift. With `s` linearly spaced
//! from 1 down to 1/steps, the sigma is `shift * s / (1 + (shift - 1) * s)`, and the model
//! receives `sigma * 1000` as its timestep. Each Euler step is `x += (sigma_next - sigma) * v`.
//! The schedule ends at a terminal sigma of 0.

use crate::error::Result;

/// Default shift for Wan2.1 T2V 1.3B (official model card).
pub const DEFAULT_SHIFT: f32 = 8.0;

/// The noise schedule: `num_steps + 1` sigmas, from 1 down to a terminal 0.
pub fn sigmas(num_steps: usize, shift: f32) -> Vec<f32> {
    let mut out: Vec<f32> = (0..num_steps)
        .map(|i| {
            let s = 1.0 - i as f32 / num_steps as f32;
            shift * s / (1.0 + (shift - 1.0) * s)
        })
        .collect();
    out.push(0.0);
    out
}

/// One Euler step, in place: `x += (sigma_next - sigma) * v`.
pub fn euler_step(x: &mut [f32], v: &[f32], sigma: f32, sigma_next: f32) {
    let dt = sigma_next - sigma;
    for (xi, vi) in x.iter_mut().zip(v) {
        *xi += dt * vi;
    }
}

/// Runs the whole schedule from `x` (initial noise). `predict(x, sigma)` returns the model's
/// velocity for the current latents at that sigma; the caller passes `sigma * 1000` as the
/// transformer timestep.
pub fn sample<F>(mut x: Vec<f32>, num_steps: usize, shift: f32, mut predict: F) -> Result<Vec<f32>>
where
    F: FnMut(&[f32], f32) -> Result<Vec<f32>>,
{
    let sig = sigmas(num_steps, shift);
    for i in 0..num_steps {
        let v = predict(&x, sig[i])?;
        euler_step(&mut x, &v, sig[i], sig[i + 1]);
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_with_shift_eight() {
        // s = 1, 0.5 for two steps: sigma(0.5) = 8 * 0.5 / (1 + 7 * 0.5) = 4 / 4.5.
        let got = sigmas(2, 8.0);
        let want = [1.0f32, 4.0 / 4.5, 0.0];
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-6, "{got:?}");
        }
    }

    #[test]
    fn shift_one_is_linear() {
        let got = sigmas(4, 1.0);
        let want = [1.0f32, 0.75, 0.5, 0.25, 0.0];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-6, "{got:?}");
        }
    }

    #[test]
    fn constant_velocity_lands_at_the_terminal_sigma() {
        // The Euler steps telescope: x ends at x0 - 1 * v, whatever the schedule.
        let out = sample(vec![2.0, -1.0], 5, DEFAULT_SHIFT, |_, _| Ok(vec![0.5, 0.5])).unwrap();
        assert!((out[0] - 1.5).abs() < 1e-5, "{out:?}");
        assert!((out[1] + 1.5).abs() < 1e-5, "{out:?}");
    }
}
