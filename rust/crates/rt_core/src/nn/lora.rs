//! Architecture-agnostic `LoRALinear` adapter that wraps any `Linear` layer.

use super::{Linear, Module};
use crate::{Result, Tensor};
use candle_core::{DType, Var};

pub struct LoRALinear {
    pub base: Linear,
    pub lora_a: Var,
    pub lora_b: Var,
    pub scale: f64,
    pub r: usize,
}

impl LoRALinear {
    pub fn new(base: Linear, r: usize, alpha: f64) -> Result<Self> {
        Self::new_with_mode(base, r, alpha, false)
    }

    pub fn new_with_mode(base: Linear, r: usize, alpha: f64, use_rslora: bool) -> Result<Self> {
        let (out_features, in_features) = base.weight.dims2()?;
        let dev = base.weight.device();
        let std = (1.0 / (in_features as f64).sqrt()) as f32;
        // Keep LoRA weights in F32 so small optimizer updates are never lost in FP16/BF16.
        let a_init = candle_core::Tensor::randn(0f32, std, (r, in_features), dev)?
            .to_dtype(DType::F32)?;
        let b_init = candle_core::Tensor::zeros((out_features, r), DType::F32, dev)?;
        let lora_a = Var::from_tensor(&a_init)?;
        let lora_b = Var::from_tensor(&b_init)?;
        let scale = if r > 0 {
            if use_rslora {
                alpha / (r as f64).sqrt()
            } else {
                alpha / r as f64
            }
        } else {
            0.0
        };
        Ok(Self {
            base,
            lora_a,
            lora_b,
            scale,
            r,
        })
    }

    pub fn forward_candle(&self, x: &candle_core::Tensor) -> Result<candle_core::Tensor> {
        let base_out = self.base.forward_candle(x)?;
        if self.r == 0 || self.scale == 0.0 {
            return Ok(base_out);
        }
        let x_f32 = x.to_dtype(DType::F32)?;
        let xa = x_f32.broadcast_matmul(&self.lora_a.as_tensor().t()?)?;
        let xab = xa.broadcast_matmul(&self.lora_b.as_tensor().t()?)?;
        let delta = (xab * self.scale)?.to_dtype(base_out.dtype())?;
        Ok(base_out.broadcast_add(&delta)?)
    }

    /// Merge `B @ A * scale` (computed in F32) directly into `base.weight` and reset `lora_b` to zero.
    pub fn merge(&mut self) -> Result<()> {
        if self.r == 0 || self.scale == 0.0 {
            return Ok(());
        }
        let delta = self
            .lora_b
            .as_tensor()
            .matmul(self.lora_a.as_tensor())?
            .affine(self.scale, 0.0)?
            .to_dtype(self.base.weight.dtype())?;
        self.base.weight = self.base.weight.broadcast_add(&delta)?;
        let zeros = candle_core::Tensor::zeros_like(self.lora_b.as_tensor())?;
        self.lora_b.set(&zeros)?;
        Ok(())
    }

    pub fn trainable_vars(&self) -> Vec<Var> {
        vec![self.lora_a.clone(), self.lora_b.clone()]
    }
}

impl Module for LoRALinear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(Tensor::from_candle(self.forward_candle(&x.inner)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn lora_stays_f32_and_merges_to_base_dtype() {
        let dev = Device::Cpu;
        let w = candle_core::Tensor::zeros((4, 8), DType::F16, &dev).unwrap();
        let base = Linear::new(w, None);
        let mut lora = LoRALinear::new(base, 2, 4.0).unwrap();
        assert_eq!(lora.lora_a.dtype(), DType::F32);
        assert_eq!(lora.lora_b.dtype(), DType::F32);

        let b_val = candle_core::Tensor::ones((4, 2), DType::F32, &dev).unwrap();
        lora.lora_b.set(&b_val).unwrap();
        let x = candle_core::Tensor::ones((1, 8), DType::F16, &dev).unwrap();
        let y = lora.forward_candle(&x).unwrap();
        assert_eq!(y.dtype(), DType::F16);

        lora.merge().unwrap();
        assert_eq!(lora.base.weight.dtype(), DType::F16);
    }
}
