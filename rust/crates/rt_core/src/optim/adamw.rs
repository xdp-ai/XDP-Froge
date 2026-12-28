//! Decoupled AdamW optimizer operating on `candle_core::Var`.

use crate::Result;
use candle_core::backprop::GradStore; //
use candle_core::{DType, Var};
use std::collections::HashMap;
use std::path::Path;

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

    pub fn save_state(&self, path: &Path) -> Result<()> {
        let mut tensors = HashMap::with_capacity(self.vars.len() * 2 + 1);
        let cpu = candle_core::Device::Cpu;
        for (index, (m, v)) in self.m.iter().zip(&self.v).enumerate() {
            tensors.insert(format!("m.{index}"), m.to_device(&cpu)?);
            tensors.insert(format!("v.{index}"), v.to_device(&cpu)?);
        }
        let step = u32::try_from(self.step_num).map_err(|_| {
            crate::RtError::InvalidArg("AdamW step count exceeds checkpoint format".to_string())
        })?;
        tensors.insert(
            "step_num".to_string(),
            candle_core::Tensor::from_vec(vec![step], 1, &cpu)?,
        );
        crate::io::save_safetensors(&tensors, path)
    }

    pub fn load_state(&mut self, path: &Path) -> Result<()> {
        let (m, v, step) = self.read_state(path)?;
        self.m = m;
        self.v = v;
        self.step_num = step;
        Ok(())
    }

    pub fn validate_state(&self, path: &Path) -> Result<()> {
        self.read_state(path).map(|_| ())
    }

    fn read_state(
        &self,
        path: &Path,
    ) -> Result<(Vec<candle_core::Tensor>, Vec<candle_core::Tensor>, usize)> {
        let tensors = candle_core::safetensors::load(path, &candle_core::Device::Cpu)?;
        if tensors.len() != self.vars.len() * 2 + 1 {
            return Err(crate::RtError::InvalidArg(format!(
                "AdamW checkpoint tensor count mismatch: expected {}, found {}",
                self.vars.len() * 2 + 1,
                tensors.len()
            )));
        }
        let step_tensor = tensors
            .get("step_num")
            .ok_or_else(|| crate::RtError::InvalidArg("AdamW checkpoint missing step_num".into()))?;
        if step_tensor.dims() != [1] || step_tensor.dtype() != DType::U32 {
            return Err(crate::RtError::InvalidArg(
                "AdamW checkpoint step_num must be a single u32 value".into(),
            ));
        }
        let step_values = step_tensor.to_vec1::<u32>()?;
        let step = *step_values.first().ok_or_else(|| {
            crate::RtError::InvalidArg("AdamW checkpoint step_num is empty".into())
        })? as usize;
        let mut m = Vec::with_capacity(self.vars.len());
        let mut v = Vec::with_capacity(self.vars.len());
        for (index, var) in self.vars.iter().enumerate() {
            let m_tensor = tensors.get(&format!("m.{index}")).ok_or_else(|| {
                crate::RtError::InvalidArg(format!("AdamW checkpoint missing m.{index}"))
            })?;
            let v_tensor = tensors.get(&format!("v.{index}")).ok_or_else(|| {
                crate::RtError::InvalidArg(format!("AdamW checkpoint missing v.{index}"))
            })?;
            if m_tensor.dims() != var.dims()
                || v_tensor.dims() != var.dims()
                || m_tensor.dtype() != DType::F32
                || v_tensor.dtype() != DType::F32
            {
                return Err(crate::RtError::InvalidArg(format!(
                    "AdamW checkpoint shape mismatch for parameter {index}"
                )));
            }
            let device = var.as_tensor().device();
            m.push(m_tensor.to_device(device)?);
            v.push(v_tensor.to_device(device)?);
        }
        Ok((m, v, step))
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

    #[test]
    fn state_round_trip_preserves_optimizer_continuation() {
        let dev = Device::Cpu;
        let path = std::env::temp_dir().join(format!(
            "adamw-state-{}-{}.safetensors",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        let initial = [1.0f32, -2.0];
        let var_a = Var::from_slice(&initial, 2, &dev).unwrap();
        let var_b = Var::from_slice(&initial, 2, &dev).unwrap();
        let mut uninterrupted =
            AdamW::new(vec![var_a.clone()], 1e-2, 0.9, 0.999, 1e-8, 0.0).unwrap();
        let mut resumed = AdamW::new(vec![var_b.clone()], 1e-2, 0.9, 0.999, 1e-8, 0.0).unwrap();

        let first_grads = var_a.as_tensor().sqr().unwrap().sum_all().unwrap().backward().unwrap();
        uninterrupted.step(&first_grads, 1.0).unwrap();
        var_b.set(var_a.as_tensor()).unwrap();
        uninterrupted.save_state(&path).unwrap();
        resumed.load_state(&path).unwrap();

        let grad_a = var_a.as_tensor().sqr().unwrap().sum_all().unwrap().backward().unwrap();
        let grad_b = var_b.as_tensor().sqr().unwrap().sum_all().unwrap().backward().unwrap();
        uninterrupted.step(&grad_a, 1.0).unwrap();
        resumed.step(&grad_b, 1.0).unwrap();

        let values_a = var_a.as_tensor().to_vec1::<f32>().unwrap();
        let values_b = var_b.as_tensor().to_vec1::<f32>().unwrap();
        for (a, b) in values_a.iter().zip(values_b) {
            assert!((a - b).abs() < 1e-6);
        }
        assert_eq!(uninterrupted.step_num, resumed.step_num);
        std::fs::remove_file(path).unwrap();
    }
}
