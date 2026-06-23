use ndarray::{s, Array1, Array2, ArrayD, ArrayView1, ArrayViewD, Axis};

// ──────────────────────────── Math helpers ────────────────────────────

fn cumprod(a: &Array1<f32>) -> Array1<f32> {
    let mut out = Array1::zeros(a.len());
    let mut acc = 1.0f32;
    for (i, &v) in a.iter().enumerate() {
        acc *= v;
        out[i] = acc;
    }
    out
}

// np.interp(xs, arange(0, fp.len()), fp) — xp is always a dense integer range.
fn interp_arange(xs: &[f32], fp: &Array1<f32>) -> Array1<f32> {
    let max_i = (fp.len() - 1) as f32;
    Array1::from_iter(xs.iter().map(|&x| {
        let x = x.clamp(0.0, max_i);
        let lo = x.floor() as usize;
        let hi = (lo + 1).min(fp.len() - 1);
        if lo == hi {
            return fp[lo];
        }
        let frac = x - lo as f32;
        fp[lo] * (1.0 - frac) + fp[hi] * frac
    }))
}

// Gaussian elimination with partial pivoting, f64 internally for stability.
// Solves a·x = b for x; a is (n×n), b is (n,).
fn linalg_solve(a: &Array2<f32>, b: &Array1<f32>) -> Array1<f32> {
    let n = b.len();
    let mut aug: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mut row: Vec<f64> = a.row(i).iter().map(|&v| v as f64).collect();
            row.push(b[i] as f64);
            row
        })
        .collect();

    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| aug[i][col].abs().partial_cmp(&aug[j][col].abs()).unwrap())
            .unwrap();
        aug.swap(col, pivot);
        let diag = aug[col][col];
        for row in col + 1..n {
            let f = aug[row][col] / diag;
            for k in col..=n {
                let sub = aug[col][k] * f;
                aug[row][k] -= sub;
            }
        }
    }

    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        x[i] = aug[i][n];
        for j in i + 1..n {
            x[i] -= aug[i][j] * x[j];
        }
        x[i] /= aug[i][i];
    }
    Array1::from_iter(x.iter().map(|&v| v as f32))
}

// np.einsum("k,bkc...->bc...", rhos, d1s)
// d1s: [b, k, c, ...], rhos: [k]  →  result: [b, c, ...]
fn weighted_sum_axis1(rhos: &Array1<f32>, d1s: &ArrayD<f32>) -> ArrayD<f32> {
    let k = rhos.len();
    debug_assert_eq!(k, d1s.shape()[1]);
    let mut out = d1s.index_axis(Axis(1), 0).to_owned() * rhos[0];
    for ki in 1..k {
        out = out + &(d1s.index_axis(Axis(1), ki).to_owned() * rhos[ki]);
    }
    out
}

// np.stack(arrays, axis=1): [b,c,H,W] × k  →  [b, k, c, H, W]
fn stack_axis1(arrays: &[ArrayD<f32>]) -> ArrayD<f32> {
    let expanded: Vec<ArrayD<f32>> = arrays.iter()
        .map(|a| a.clone().insert_axis(Axis(1)))
        .collect();
    let views: Vec<ArrayViewD<f32>> = expanded.iter().map(|a| a.view()).collect();
    ndarray::concatenate(Axis(1), &views).unwrap()
}

// ──────────────────────────── Config ────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PredictionType { Epsilon, Sample, VPrediction }

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SolverType { Bh1, Bh2 }

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TimestepSpacing { Linspace, Leading, Trailing }

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub num_train_timesteps: usize,
    pub beta_start: f32,
    pub beta_end: f32,
    pub solver_order: usize,
    pub prediction_type: PredictionType,
    pub thresholding: bool,
    pub dynamic_thresholding_ratio: f32,
    pub sample_max_value: f32,
    pub predict_x0: bool,
    pub solver_type: SolverType,
    pub lower_order_final: bool,
    pub disable_corrector: Vec<usize>,
    pub use_karras_sigmas: bool,
    pub timestep_spacing: TimestepSpacing,
    pub steps_offset: i64,
    pub sigma_min: Option<f32>,
    pub sigma_max: Option<f32>,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            num_train_timesteps: 1000,
            beta_start: 0.00085,
            beta_end: 0.012,
            solver_order: 2,
            prediction_type: PredictionType::Epsilon,
            thresholding: false,
            dynamic_thresholding_ratio: 0.995,
            sample_max_value: 1.0,
            predict_x0: true,
            solver_type: SolverType::Bh2,
            lower_order_final: true,
            disable_corrector: vec![],
            use_karras_sigmas: false,
            timestep_spacing: TimestepSpacing::Linspace,
            steps_offset: 0,
            sigma_min: None,
            sigma_max: None,
        }
    }
}

// ──────────────────────────── Scheduler ────────────────────────────

pub struct UniPCScheduler {
    config: SchedulerConfig,
    alphas_cumprod: Array1<f32>,

    pub sigmas: Array1<f32>,
    pub timesteps: Array1<i64>,

    num_inference_steps: Option<usize>,
    model_outputs: Vec<Option<ArrayD<f32>>>,
    timestep_list: Vec<Option<i64>>,
    lower_order_nums: usize,
    this_order: usize,
    last_sample: Option<ArrayD<f32>>,
    step_index: Option<usize>,
}

impl UniPCScheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        let n = config.num_train_timesteps;
        // Python evaluates beta_start**0.5 and beta_end**0.5 in f64 (Python float),
        // then np.linspace computes in f64 before casting to f32.  Mirror that here.
        let betas: Array1<f32> = {
            let start = (config.beta_start as f64).sqrt();
            let end = (config.beta_end as f64).sqrt();
            ndarray::Array1::<f64>::linspace(start, end, n).mapv(|x| (x * x) as f32)
        };
        let alphas = 1.0 - &betas;
        let alphas_cumprod = cumprod(&alphas);
        let so = config.solver_order;
        Self {
            config,
            alphas_cumprod,
            sigmas: Array1::zeros(0),
            timesteps: Array1::zeros(0),
            num_inference_steps: None,
            model_outputs: vec![None; so],
            timestep_list: vec![None; so],
            lower_order_nums: 0,
            this_order: 0,
            last_sample: None,
            step_index: None,
        }
    }

    pub fn init_noise_sigma(&self) -> f32 {
        1.0
    }

    fn sigma_to_alpha_sigma_t(sigma: f32) -> (f32, f32) {
        let alpha_t = 1.0 / (sigma * sigma + 1.0).sqrt();
        (alpha_t, sigma * alpha_t)
    }

    pub fn set_timesteps(&mut self, num_inference_steps: usize) {
        let n = self.config.num_train_timesteps;

        let timesteps: Array1<i64> = match self.config.timestep_spacing {
            TimestepSpacing::Linspace => {
                // np.linspace(0, n-1, steps+1).round()[::-1][:-1]
                // Reverse the (steps+1) values, drop the last (which is 0).
                let raw = Array1::linspace(0.0f32, (n - 1) as f32, num_inference_steps + 1)
                    .mapv(|x| x.round() as i64);
                Array1::from_iter(raw.iter().rev().take(num_inference_steps).copied())
            }
            TimestepSpacing::Leading => {
                // (arange(0, steps+1) * step_ratio).round()[::-1][:-1]
                let step_ratio = n / (num_inference_steps + 1);
                let raw: Vec<i64> = (0..=num_inference_steps)
                    .map(|i| (i * step_ratio) as i64 + self.config.steps_offset)
                    .collect();
                Array1::from_iter(raw.iter().rev().take(num_inference_steps).copied())
            }
            TimestepSpacing::Trailing => {
                let step_ratio = n as f32 / num_inference_steps as f32;
                Array1::from_iter((0..num_inference_steps).map(|i| {
                    ((n as f32 - i as f32 * step_ratio).round() as i64 - 1).max(0)
                }))
            }
        };

        // sigmas_full[t] = sqrt((1-alphas_cumprod[t]) / alphas_cumprod[t])
        // Python does `** 0.5` with a Python float (f64) operand which causes numpy
        // to promote to f64 for the sqrt then cast back to f32.  Match that here.
        let sigmas_full: Array1<f32> = self
            .alphas_cumprod
            .mapv(|ac| (((1.0 - ac as f64) / ac as f64).sqrt()) as f32);

        // interpolate at each timestep position
        let ts_f32: Vec<f32> = timesteps.iter().map(|&t| t as f32).collect();
        let mut sigmas_vec = interp_arange(&ts_f32, &sigmas_full).to_vec();
        // append terminal sigma (at index 0 of alphas_cumprod, i.e. t=0)
        sigmas_vec.push(((1.0 - self.alphas_cumprod[0]) / self.alphas_cumprod[0]).sqrt());

        let so = self.config.solver_order;
        self.sigmas = Array1::from(sigmas_vec);
        self.timesteps = timesteps;
        self.num_inference_steps = Some(num_inference_steps);
        self.model_outputs = vec![None; so];
        self.timestep_list = vec![None; so];
        self.lower_order_nums = 0;
        self.this_order = 0;
        self.last_sample = None;
        self.step_index = None;
    }

    fn init_step_index(&mut self, timestep: i64) {
        let candidates: Vec<usize> = self
            .timesteps
            .iter()
            .enumerate()
            .filter(|&(_, &t)| t == timestep)
            .map(|(i, _)| i)
            .collect();
        self.step_index = Some(match candidates.len() {
            0 => self.timesteps.len() - 1,
            1 => candidates[0],
            _ => candidates[1],
        });
    }

    // ── Convert UNet output to the internal representation (x0 or epsilon) ──
    fn do_convert_model_output(
        &self,
        si: usize,
        model_output: &ArrayD<f32>,
        sample: &ArrayD<f32>,
    ) -> ArrayD<f32> {
        let (alpha_t, sigma_t) = Self::sigma_to_alpha_sigma_t(self.sigmas[si]);
        if self.config.predict_x0 {
            match self.config.prediction_type {
                PredictionType::Epsilon => (sample - sigma_t * model_output) / alpha_t,
                PredictionType::Sample => model_output.clone(),
                PredictionType::VPrediction => alpha_t * sample - sigma_t * model_output,
            }
        } else {
            match self.config.prediction_type {
                PredictionType::Epsilon => model_output.clone(),
                PredictionType::Sample => (sample - alpha_t * model_output) / sigma_t,
                PredictionType::VPrediction => alpha_t * model_output + sigma_t * sample,
            }
        }
    }

    // ── Shared BH coefficient construction (r matrix, b vector) ──
    fn bh_coeffs(&self, order: usize, rks: &Array1<f32>, hh: f32) -> (Array2<f32>, Array1<f32>, f32) {
        let b_h = match self.config.solver_type {
            SolverType::Bh1 => hh,
            SolverType::Bh2 => hh.exp_m1(),
        };
        let mut h_phi_k = hh.exp_m1() / hh - 1.0;
        let mut factorial_i = 1usize;
        let mut r_rows: Vec<Array1<f32>> = Vec::with_capacity(order);
        let mut b_vals: Vec<f32> = Vec::with_capacity(order);

        for i in 1..=order {
            r_rows.push(rks.mapv(|x| x.powi(i as i32 - 1)));
            b_vals.push(h_phi_k * factorial_i as f32 / b_h);
            factorial_i *= i + 1;
            h_phi_k = h_phi_k / hh - 1.0 / factorial_i as f32;
        }

        let views: Vec<ArrayView1<f32>> = r_rows.iter().map(|a| a.view()).collect();
        let r = ndarray::stack(Axis(0), &views).unwrap();
        (r, Array1::from(b_vals), b_h)
    }

    // ── Predictor: UniPC-p BH update ──
    fn do_uni_p_bh(
        &self,
        si: usize,
        model_outputs: &[Option<ArrayD<f32>>],
        sample: &ArrayD<f32>,
        order: usize,
    ) -> ArrayD<f32> {
        let so = self.config.solver_order;
        let m0 = model_outputs[so - 1].as_ref().unwrap();

        let (sigma_t_raw, sigma_s0_raw) = (self.sigmas[si + 1], self.sigmas[si]);
        let (alpha_t, sigma_t) = Self::sigma_to_alpha_sigma_t(sigma_t_raw);
        let (alpha_s0, sigma_s0) = Self::sigma_to_alpha_sigma_t(sigma_s0_raw);

        let lambda_t = alpha_t.ln() - sigma_t.ln();
        let lambda_s0 = alpha_s0.ln() - sigma_s0.ln();
        let h = lambda_t - lambda_s0;
        let hh = if self.config.predict_x0 { -h } else { h };
        let h_phi_1 = hh.exp_m1();

        let mut rks_vec: Vec<f32> = Vec::new();
        let mut d1s_vec: Vec<ArrayD<f32>> = Vec::new();
        for i in 1..order {
            let mi = model_outputs[so - 1 - i].as_ref().unwrap();
            let (a_si, sg_si) = Self::sigma_to_alpha_sigma_t(self.sigmas[si - i]);
            let lambda_si = a_si.ln() - sg_si.ln();
            let rk = (lambda_si - lambda_s0) / h;
            rks_vec.push(rk);
            d1s_vec.push((mi - m0) / rk);
        }
        rks_vec.push(1.0);
        let rks = Array1::from(rks_vec);

        let (r, b, b_h) = self.bh_coeffs(order, &rks, hh);

        let rhos_p: Array1<f32> = if d1s_vec.is_empty() {
            Array1::zeros(0)
        } else if order == 2 {
            Array1::from(vec![0.5f32])
        } else {
            let n = order - 1;
            linalg_solve(&r.slice(s![..n, ..n]).to_owned(), &b.slice(s![..n]).to_owned())
        };

        let x_t_ = if self.config.predict_x0 {
            (sigma_t / sigma_s0) * sample - alpha_t * h_phi_1 * m0
        } else {
            (alpha_t / alpha_s0) * sample - sigma_t * h_phi_1 * m0
        };

        if d1s_vec.is_empty() {
            return x_t_;
        }

        let pred_res = weighted_sum_axis1(&rhos_p, &stack_axis1(&d1s_vec));
        if self.config.predict_x0 {
            x_t_ - alpha_t * b_h * &pred_res
        } else {
            x_t_ - sigma_t * b_h * &pred_res
        }
    }

    // ── Corrector: UniPC-c BH update ──
    fn do_uni_c_bh(
        &self,
        si: usize,
        this_model_output: &ArrayD<f32>,
        model_outputs: &[Option<ArrayD<f32>>],
        last_sample: &ArrayD<f32>,
        order: usize,
    ) -> ArrayD<f32> {
        let so = self.config.solver_order;
        let m0 = model_outputs[so - 1].as_ref().unwrap();

        let (sigma_t_raw, sigma_s0_raw) = (self.sigmas[si], self.sigmas[si - 1]);
        let (alpha_t, sigma_t) = Self::sigma_to_alpha_sigma_t(sigma_t_raw);
        let (alpha_s0, sigma_s0) = Self::sigma_to_alpha_sigma_t(sigma_s0_raw);

        let lambda_t = alpha_t.ln() - sigma_t.ln();
        let lambda_s0 = alpha_s0.ln() - sigma_s0.ln();
        let h = lambda_t - lambda_s0;
        let hh = if self.config.predict_x0 { -h } else { h };
        let h_phi_1 = hh.exp_m1();

        let mut rks_vec: Vec<f32> = Vec::new();
        let mut d1s_vec: Vec<ArrayD<f32>> = Vec::new();
        for i in 1..order {
            let mi = model_outputs[so - 1 - i].as_ref().unwrap();
            let (a_si, sg_si) = Self::sigma_to_alpha_sigma_t(self.sigmas[si - i - 1]);
            let lambda_si = a_si.ln() - sg_si.ln();
            let rk = (lambda_si - lambda_s0) / h;
            rks_vec.push(rk);
            d1s_vec.push((mi - m0) / rk);
        }
        rks_vec.push(1.0);
        let rks = Array1::from(rks_vec);

        let (r, b, b_h) = self.bh_coeffs(order, &rks, hh);

        let rhos_c: Array1<f32> = if order == 1 {
            Array1::from(vec![0.5f32])
        } else {
            linalg_solve(&r, &b)
        };

        let x_t_ = if self.config.predict_x0 {
            (sigma_t / sigma_s0) * last_sample - alpha_t * h_phi_1 * m0
        } else {
            (alpha_t / alpha_s0) * last_sample - sigma_t * h_phi_1 * m0
        };

        let d1_t = this_model_output - m0;
        let rc_last = rhos_c[rhos_c.len() - 1];

        let combined = if !d1s_vec.is_empty() {
            let n = rhos_c.len() - 1;
            let corr_res = weighted_sum_axis1(
                &rhos_c.slice(s![..n]).to_owned(),
                &stack_axis1(&d1s_vec),
            );
            corr_res + rc_last * &d1_t
        } else {
            rc_last * &d1_t
        };

        if self.config.predict_x0 {
            x_t_ - alpha_t * b_h * &combined
        } else {
            x_t_ - sigma_t * b_h * &combined
        }
    }

    // ── Public API ──

    pub fn step(
        &mut self,
        model_output: &ArrayD<f32>,
        timestep: i64,
        sample: &ArrayD<f32>,
    ) -> ArrayD<f32> {
        assert!(
            self.num_inference_steps.is_some(),
            "call set_timesteps before step"
        );

        if self.step_index.is_none() {
            self.init_step_index(timestep);
        }
        let si = self.step_index.unwrap();
        let so = self.config.solver_order;

        let use_corrector = si > 0
            && !self.config.disable_corrector.contains(&(si - 1))
            && self.last_sample.is_some();

        // Clone what the corrector needs before any mutation
        let model_output_convert = self.do_convert_model_output(si, model_output, sample);

        // Corrector — runs against model_outputs BEFORE the ring-buffer shift
        let sample: ArrayD<f32> = if use_corrector {
            let mo_snap = self.model_outputs.clone();
            let last = self.last_sample.as_ref().unwrap().clone();
            let corr_order = self.this_order;
            self.do_uni_c_bh(si, &model_output_convert, &mo_snap, &last, corr_order)
        } else {
            sample.clone()
        };

        // Shift ring buffer and push new converted output
        for i in 0..so - 1 {
            self.model_outputs[i] = self.model_outputs[i + 1].clone();
            self.timestep_list[i] = self.timestep_list[i + 1];
        }
        self.model_outputs[so - 1] = Some(model_output_convert);
        self.timestep_list[so - 1] = Some(timestep);

        // Determine this step's predictor order
        let n = self.num_inference_steps.unwrap();
        let raw_order = if self.config.lower_order_final {
            so.min(n - si)
        } else {
            so
        };
        self.this_order = raw_order.min(self.lower_order_nums + 1);
        debug_assert!(self.this_order > 0);

        self.last_sample = Some(sample.clone());

        // Predictor — runs against model_outputs AFTER the shift
        let mo_snap = self.model_outputs.clone();
        let pred_order = self.this_order;
        let prev_sample = self.do_uni_p_bh(si, &mo_snap, &sample, pred_order);

        if self.lower_order_nums < so {
            self.lower_order_nums += 1;
        }
        self.step_index = Some(si + 1);

        prev_sample
    }
}
