//! The Wan2.1 flow-matching sampler: the shifted schedule and UniPC, Wan's default solver.
//!
//! Wan's 1.3B text-to-video model uses a static time shift (the official card recommends
//! `sample_shift = 8`), unlike FLUX.2's resolution-dependent shift. The sigmas are
//! `linspace(1, 1/1000, steps + 1)[:-1]`, shifted by `shift * s / (1 + (shift - 1) * s)`, with a
//! terminal sigma of 0. The model receives `sigma * 1000` as its timestep.
//!
//! The solver is UniPC with the B(h)2 update, order 2 and a final order-1 step, as in Wan's
//! `FlowUniPCMultistepScheduler` and diffusers' `UniPCMultistepScheduler` with flow sigmas. The
//! model's velocity `v` gives the x0 prediction `x - sigma * v`. Each step runs a corrector on the
//! previous step and a predictor to the next sigma, so the model is called once per step.

use crate::error::Result;

/// Default shift for Wan2.1 T2V 1.3B (official model card).
pub const DEFAULT_SHIFT: f32 = 8.0;

/// `1 / num_train_timesteps`: the smallest sigma in the linspace before shifting.
const MIN_SIGMA: f64 = 0.001;

/// The noise schedule: `num_steps + 1` sigmas, from just under 1 down to a terminal 0.
pub fn sigmas(num_steps: usize, shift: f32) -> Vec<f64> {
    let shift = shift as f64;
    let n = num_steps as f64;
    let mut out: Vec<f64> = (0..num_steps)
        .map(|i| {
            let s = 1.0 + i as f64 * (MIN_SIGMA - 1.0) / n;
            let sigma = shift * s / (1.0 + (shift - 1.0) * s);
            // diffusers nudges a leading sigma of exactly 1 down by 1e-6.
            if (sigma - 1.0).abs() < 1e-6 { sigma - 1e-6 } else { sigma }
        })
        .collect();
    out.push(0.0);
    out
}

/// Half log-SNR, `lambda(s) = log(1 - s) - log(s)` for the flow sigma `s`.
fn lambda(s: f64) -> f64 {
    (1.0 - s).ln() - s.ln()
}

/// UniPC state for one sampling run.
pub struct UniPc {
    sigmas: Vec<f64>,
    steps: usize,
    /// The x0 predictions of the last two steps, oldest first.
    hist: Vec<Vec<f64>>,
    /// The sample after the previous step's corrector, used by this step's corrector.
    last_sample: Option<Vec<f64>>,
    lower_order_nums: usize,
    this_order: usize,
}

impl UniPc {
    pub fn new(num_steps: usize, shift: f32) -> UniPc {
        UniPc {
            sigmas: sigmas(num_steps, shift),
            steps: num_steps,
            hist: Vec::with_capacity(2),
            last_sample: None,
            lower_order_nums: 0,
            this_order: 1,
        }
    }

    /// One step from `sigmas[i]` to `sigmas[i + 1]`. `x` is the current sample and `v` the
    /// model's velocity at it. Returns the sample at the next sigma.
    pub fn step(&mut self, i: usize, x: &[f64], v: &[f64]) -> Vec<f64> {
        let s_i = self.sigmas[i];
        let m: Vec<f64> = x.iter().zip(v).map(|(x, v)| x - s_i * v).collect();

        // The corrector refines this step's predictor input with the new x0 prediction. It runs
        // with the previous step's order, so it must come before this step's order is set.
        let mut sample = x.to_vec();
        if i > 0 {
            if let Some(last) = self.last_sample.take() {
                sample = self.correct(i, &last, &m);
            }
        }
        if self.hist.len() == 2 {
            self.hist.remove(0);
        }
        self.hist.push(m);

        // Lower order at the end (order 1 on the last step) and while history is short.
        let order = 2usize.min(self.steps - i).min(self.lower_order_nums + 1);
        self.this_order = order;
        self.last_sample = Some(sample.clone());
        let next = self.predict(i, &sample, order);
        if self.lower_order_nums < 2 {
            self.lower_order_nums += 1;
        }
        next
    }

    /// The UniC corrector at step `i`. `last` is the previous step's corrected sample (the one the
    /// predictor started from) and `m` the x0 prediction at this step's predictor output. The
    /// history holds the x0 predictions up to step `i - 1`.
    fn correct(&self, i: usize, last: &[f64], m: &[f64]) -> Vec<f64> {
        let q = self.this_order;
        let (s_t, s0) = (self.sigmas[i], self.sigmas[i - 1]);
        let m0 = self.hist.last().expect("corrector needs the previous x0 prediction");
        let h = lambda(s_t) - lambda(s0);
        let hh = -h;

        // Earlier steps' differences, D1 = (m_k - m0) / r_k, for the order-2 term.
        let mut d1s = Vec::new();
        let mut rks = Vec::new();
        for k in 1..q {
            let mk = &self.hist[self.hist.len() - 1 - k];
            let rk = (lambda(self.sigmas[i - (k + 1)]) - lambda(s0)) / h;
            rks.push(rk);
            d1s.push(mk.iter().zip(m0).map(|(a, b)| (a - b) / rk).collect::<Vec<f64>>());
        }
        rks.push(1.0);

        let (h_phi_1, b_h, b) = coefficients(hh, q);
        // rhos[..q-1] weight the difference terms, the last one weights the new difference.
        let rhos: Vec<f64> = if q == 1 {
            vec![0.5]
        } else {
            // R = [[1, 1], [r, 1]]; solve R * rhos = b.
            let r = rks[0];
            let rho0 = (b[0] - b[1]) / (1.0 - r);
            vec![rho0, b[0] - rho0]
        };

        let a_t = 1.0 - s_t;
        let c_x = s_t / s0;
        (0..last.len())
            .map(|j| {
                let mut corr = rhos[q - 1] * (m[j] - m0[j]);
                for (k, d) in d1s.iter().enumerate() {
                    corr += rhos[k] * d[j];
                }
                c_x * last[j] - a_t * h_phi_1 * m0[j] - a_t * b_h * corr
            })
            .collect()
    }

    /// The UniP predictor from `sigmas[i]` to `sigmas[i + 1]`, from the sample `x` and with the
    /// current x0 prediction at the end of the history.
    fn predict(&self, i: usize, x: &[f64], q: usize) -> Vec<f64> {
        let m0 = self.hist.last().expect("predictor needs the current x0 prediction");
        let (s_t, s0) = (self.sigmas[i + 1], self.sigmas[i]);
        // The last step goes to sigma 0, where the log-SNR is infinite. The order-1 update reduces
        // to the x0 prediction there, which is what the formula below gives in the limit.
        if s_t == 0.0 {
            return m0.clone();
        }
        let h = lambda(s_t) - lambda(s0);
        let hh = -h;

        let mut d1 = None;
        if q == 2 {
            let mk = &self.hist[self.hist.len() - 2];
            let rk = (lambda(self.sigmas[i - 1]) - lambda(s0)) / h;
            d1 = Some(mk.iter().zip(m0).map(|(a, b)| (a - b) / rk).collect::<Vec<f64>>());
        }
        let (h_phi_1, b_h, _) = coefficients(hh, q);
        let a_t = 1.0 - s_t;
        let c_x = s_t / s0;
        (0..x.len())
            .map(|j| {
                let mut corr = 0.0;
                if let Some(d) = &d1 {
                    corr = 0.5 * d[j];
                }
                c_x * x[j] - a_t * h_phi_1 * m0[j] - a_t * b_h * corr
            })
            .collect()
    }
}

/// The B(h)2 coefficients for order `q` (1 or 2): `h * phi_1(h)`, `B(h)`, and the `b` vector of
/// the order-`q` system, for `hh = -h`.
fn coefficients(hh: f64, q: usize) -> (f64, f64, Vec<f64>) {
    let h_phi_1 = hh.exp_m1();
    let b_h = hh.exp_m1();
    let mut h_phi_k = h_phi_1 / hh - 1.0;
    let mut factorial = 1.0;
    let mut b = Vec::with_capacity(q);
    for i in 1..=q {
        b.push(h_phi_k * factorial / b_h);
        factorial *= (i + 1) as f64;
        h_phi_k = h_phi_k / hh - 1.0 / factorial;
    }
    (h_phi_1, b_h, b)
}

/// The update rule. UniPC is Wan's default; Euler is the plain first-order flow step, kept for
/// comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Solver {
    Euler,
    UniPc,
}

impl Solver {
    pub fn parse(name: &str) -> Option<Solver> {
        match name {
            "euler" => Some(Solver::Euler),
            "unipc" => Some(Solver::UniPc),
            _ => None,
        }
    }
}

/// Runs the whole schedule from `x` (initial noise). `predict(x, sigma)` returns the model's
/// velocity for the current latents at that sigma; the caller passes `sigma * 1000` as the
/// transformer timestep.
pub fn sample<F>(x: Vec<f32>, num_steps: usize, shift: f32, solver: Solver, mut predict: F) -> Result<Vec<f32>>
where
    F: FnMut(&[f32], f32) -> Result<Vec<f32>>,
{
    let mut unipc = UniPc::new(num_steps, shift);
    let sig = sigmas(num_steps, shift);
    let mut x: Vec<f64> = x.into_iter().map(f64::from).collect();
    for (i, &sigma) in sig.iter().take(num_steps).enumerate() {
        let xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let v = predict(&xf, sigma as f32)?;
        let v: Vec<f64> = v.into_iter().map(f64::from).collect();
        x = match solver {
            Solver::UniPc => unipc.step(i, &x, &v),
            Solver::Euler => {
                let dt = sig[i + 1] - sig[i];
                x.iter().zip(&v).map(|(x, v)| x + dt * v).collect()
            }
        };
    }
    Ok(x.into_iter().map(|v| v as f32).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_matches_diffusers() {
        // diffusers' FlowMatchEulerDiscreteScheduler / UniPCMultistepScheduler, flow sigmas,
        // shift 8, 6 steps.
        let got = sigmas(6, 8.0);
        let want = [
            0.9999989867210388,
            0.9756383299827576,
            0.941259503364563,
            0.8890862464904785,
            0.8004793524742126,
            0.6168009042739868,
            0.0,
        ];
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-6, "{got:?}");
        }
    }

    #[test]
    fn shift_one_is_linear_from_just_under_one_to_zero() {
        let got = sigmas(4, 1.0);
        assert_eq!(got.len(), 5);
        assert!((got[1] - (1.0 - 0.999 / 4.0)).abs() < 1e-9, "{got:?}");
        assert_eq!(got[4], 0.0);
    }

    #[test]
    fn unipc_matches_diffusers_trajectory() {
        // Reference: diffusers' UniPCMultistepScheduler (prediction_type flow_prediction,
        // use_flow_sigmas, flow_shift 8, solver_order 2, bh2, lower_order_final, final sigma 0),
        // 6 steps, on the synthetic field v = x (0.5 + s) - 0.2 s + 0.1 sin(3 x), from
        // x0 = [0.3, -1.2, 0.8, 0.05]. Final sample from diffusers:
        let field = |x: &[f32], s: f32| -> Result<Vec<f32>> {
            Ok(x.iter().map(|&x| x * (0.5 + s) - 0.2 * s + 0.1 * (3.0 * x).sin()).collect())
        };
        let out = sample(vec![0.3, -1.2, 0.8, 0.05], 6, 8.0, Solver::UniPc, field).unwrap();
        let want = [0.10492712f32, -0.07183027, 0.17050734, 0.08543361];
        for (g, w) in out.iter().zip(want) {
            assert!((g - w).abs() < 2e-4, "{out:?}");
        }
        // The same field over 50 steps, also from diffusers.
        let out = sample(vec![0.3, -1.2, 0.8, 0.05], 50, 8.0, Solver::UniPc, field).unwrap();
        let want = [0.13213180f32, -0.32494730, 0.28951073, 0.06269871];
        for (g, w) in out.iter().zip(want) {
            assert!((g - w).abs() < 2e-4, "{out:?}");
        }
    }

}
