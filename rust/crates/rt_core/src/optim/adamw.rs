//! Decoupled AdamW optimizer operating on `candle_core::Var`.

use crate::Result;
use candle_core::backprop::GradStore; //
use candle_core::{DType, Var};

pub struct AdamW {
    vars: Vec<Var>,
    m: Vec<candle_core::Tensor>,
    v: Vec<candle_core::Tensor>,
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub step_num: usize,
}

impl AdamW {
    pub fn new(
        vars: Vec<Var>,
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        weight_decay: f64,
    ) -> Result<Self> {
        let mut m = Vec::with_capacity(vars.len());
        let mut v = Vec::with_capacity(vars.len());
        for var in &vars {
            let t = var.as_tensor();
            m.push(candle_core::Tensor::zeros(
                t.dims(),
                DType::F32,
                t.device(),
            )?);
            v.push(candle_core::Tensor::zeros(
                t.dims(),
                DType::F32,
                t.device(),
            )?);
        }
        Ok(Self {
            vars,
            m,
            v,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            step_num: 0,
        })
    }

    pub fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    /// Performs an AdamW step. Returns `found_inf` so callers can pass it to `GradScaler::update`.
    pub fn step(&mut self, grads: &GradStore, inv_scale: f64) -> Result<bool> {
        self.step_clipped(grads, inv_scale, 0.0)
    }

    /// Performs a clipped AdamW step with all-or-nothing NaN/Inf protection:
    /// - Scans every gradient in `f64` before touching any parameter or `step_num`.
    /// - If any gradient is non-finite (`NaN`/`Inf`), skips the entire step and returns `Ok(true)`.
    /// - Otherwise updates all parameters and returns `Ok(false)`.
    pub fn step_clipped(
        &mut self,
        grads: &GradStore,
        inv_scale: f64,
        max_grad_norm: f64,
    ) -> Result<bool> {
        let grad_vec: Vec<Option<candle_core::Tensor>> =
            self.vars.iter().map(|v| grads.get(v).cloned()).collect();
        self.step_accum(&grad_vec, inv_scale, max_grad_norm)
    }

    /// Performs a clipped AdamW step from accumulated gradient tensors (one per trainable `Var`).
    pub fn step_accum(
        &mut self,
        acc_grads: &[Option<candle_core::Tensor>],
        inv_scale: f64,
        max_grad_norm: f64,
    ) -> Result<bool> {
        let mut sq_sum = 0.0f64;
        for g_opt in acc_grads.iter().take(self.vars.len()) {
            if let Some(g_raw) = g_opt {
                let g_f64 = g_raw.to_dtype(DType::F64)?.affine(inv_scale, 0.0)?;
                let s = g_f64.sqr()?.sum_all()?.to_scalar::<f64>()?;
                if !s.is_finite() {
                    return Ok(true);
                }
                sq_sum += s;
            }
        }
        let norm = sq_sum.sqrt();
        if !norm.is_finite() {
            return Ok(true);
        }

        let clip_coef = if max_grad_norm > 0.0 && norm > max_grad_norm && norm > 0.0 {
            max_grad_norm / norm
        } else {
            1.0
        };
        let eff_scale = inv_scale * clip_coef;

        self.step_num += 1;
        let t = self.step_num as f64;
        let bias_c1 = 1.0 - self.beta1.powf(t);
        let bias_c2 = 1.0 - self.beta2.powf(t);

        for (i, var) in self.vars.iter().enumerate() {
            let Some(g_raw) = acc_grads.get(i).and_then(|o| o.as_ref()) else {
                continue;
            };
            let orig_dtype = var.dtype();
            let p = var.as_tensor().to_dtype(DType::F32)?;
            let g = g_raw.to_dtype(DType::F32)?.affine(eff_scale, 0.0)?;

            let m_term = self.m[i].affine(self.beta1, 0.0)?;
            let g_term = g.affine(1.0 - self.beta1, 0.0)?;
            let m_new = m_term.add(&g_term)?;

            let v_term = self.v[i].affine(self.beta2, 0.0)?;
            let g_sq_term = g.sqr()?.affine(1.0 - self.beta2, 0.0)?;
            let v_new = v_term.add(&g_sq_term)?;

            let m_hat = m_new.affine(1.0 / bias_c1, 0.0)?;
            let v_hat = v_new.affine(1.0 / bias_c2, 0.0)?;
            let denom = v_hat.sqrt()?.affine(1.0, self.eps)?;
            let update = m_hat.div(&denom)?;

            let decayed = p.affine(1.0 - self.lr * self.weight_decay, 0.0)?;
            let step_update = update.affine(self.lr, 0.0)?;
            let next_p = decayed.sub(&step_update)?;

            self.m[i] = m_new;
            self.v[i] = v_new;
            let casted = next_p.to_dtype(orig_dtype)?;
            var.set(&casted)?;
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn step_clipped_skips_entire_step_on_nan() {
        let dev = Device::Cpu;
        let v = Var::from_slice(&[1.0f32, 2.0], 2, &dev).unwrap();
        let mut opt = AdamW::new(vec![v.clone()], 1e-2, 0.9, 0.999, 1e-8, 0.0).unwrap();

        // Build a NaN loss gradient.
        let bad = candle_core::Tensor::from_vec(vec![f32::NAN, 1.0], 2, &dev).unwrap();
        let loss = v.as_tensor().mul(&bad).unwrap().sum_all().unwrap();
        let grads = loss.backward().unwrap();

        let found_inf = opt.step_clipped(&grads, 1.0, 1.0).unwrap();
        assert!(found_inf);
        assert_eq!(opt.step_num, 0);
        assert_eq!(v.as_tensor().to_vec1::<f32>().unwrap(), vec![1.0, 2.0]);
    }
}
