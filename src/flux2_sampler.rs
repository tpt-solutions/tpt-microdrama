//! The FLUX.2 klein sampler: the flow-matching Euler schedule and the loop.
//!
//! Mirrors diffusers' `FlowMatchEulerDiscreteScheduler` with dynamic
//! (resolution-dependent, exponential) shifting, as the FLUX.2 pipeline uses it:
//! `mu` depends on the number of image tokens and the step count, and the
//! sigmas are linspace(1, 1/n, n) pushed through the time shift, then a zero
//! sigma is appended. Each step is `x += (sigma_next - sigma) * v`.

use crate::error::Result;

/// The shift parameter `mu` for an image with `image_seq_len` tokens, sampled in
/// `num_steps` steps. Same constants as diffusers' `compute_empirical_mu`.
pub fn empirical_mu(image_seq_len: usize, num_steps: usize) -> f64 {
    let (a1, b1) = (8.73809524e-05, 1.89833333);
    let (a2, b2) = (0.00016927, 0.45666666);
    let len = image_seq_len as f64;
    if image_seq_len > 4300 {
        return a2 * len + b2;
    }
    let m_200 = a2 * len + b2;
    let m_10 = a1 * len + b1;
    let a = (m_200 - m_10) / 190.0;
    let b = m_200 - 200.0 * a;
    a * num_steps as f64 + b
}

/// The noise schedule: `num_steps + 1` sigmas, from near 1 down to a terminal 0.
pub fn sigmas(num_steps: usize, image_seq_len: usize) -> Vec<f32> {
    let mu = empirical_mu(image_seq_len, num_steps);
    let emu = mu.exp();
    let mut out: Vec<f32> = (0..num_steps)
        .map(|i| {
            // linspace(1, 1/n, n)
            let t = if num_steps == 1 {
                1.0
            } else {
                1.0 + (1.0 / num_steps as f64 - 1.0) * i as f64 / (num_steps - 1) as f64
            };
            // Exponential time shift with sigma = 1.
            (emu / (emu + (1.0 / t - 1.0))) as f32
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

/// Runs the whole schedule. `round` is applied to the latents as they are stored: once to
/// the initial noise and after every step (diffusers keeps them in bf16, so pass
/// `round_bf16`; pass `|v| v` to keep f32). `predict(x, sigma)` returns the model's velocity
/// for the current latents at that sigma. The model is given `sigma` as its timestep,
/// which is how the pipeline calls it (`timestep / 1000`).
pub fn sample<F>(
    mut x: Vec<f32>,
    num_steps: usize,
    image_seq_len: usize,
    round: fn(f32) -> f32,
    mut predict: F,
) -> Result<Vec<f32>>
where
    F: FnMut(&[f32], f32) -> Result<Vec<f32>>,
{
    let sig = sigmas(num_steps, image_seq_len);
    for v in x.iter_mut() {
        *v = round(*v);
    }
    for i in 0..num_steps {
        let v = predict(&x, sig[i])?;
        euler_step(&mut x, &v, sig[i], sig[i + 1]);
        for val in x.iter_mut() {
            *val = round(*val);
        }
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values from diffusers' `FlowMatchEulerDiscreteScheduler` with
    /// `compute_empirical_mu`, for the klein scheduler config.
    #[test]
    fn schedule_matches_diffusers() {
        let mu = empirical_mu(256, 4);
        assert!((mu - 1.965567161408539).abs() < 1e-9, "mu {mu}");

        let want4_256 = [1.0f32, 0.95539075, 0.87713426, 0.704_111_7, 0.0];
        assert_close(&sigmas(4, 256), &want4_256);

        let want8_1024 = [
            1.0f32, 0.981_072_2, 0.956_922_3, 0.925_043_3, 0.881_017_8, 0.816_270_1, 0.711_666_5, 0.514_044_8, 0.0,
        ];
        assert_close(&sigmas(8, 1024), &want8_1024);
    }

    fn assert_close(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-6, "{g} vs {w}");
        }
    }

    #[test]
    fn euler_step_moves_toward_the_next_sigma() {
        // With a constant velocity v, x ends at x0 + (0 - 1) * v after the whole schedule.
        let out = sample(vec![2.0, -1.0], 4, 256, |v| v, |_, _| Ok(vec![0.5, 0.5])).unwrap();
        assert!((out[0] - 1.5).abs() < 1e-5, "{out:?}");
        assert!((out[1] + 1.5).abs() < 1e-5, "{out:?}");
    }
}
