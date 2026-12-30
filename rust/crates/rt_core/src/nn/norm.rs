//! `RmsNorm` and `LayerNorm` layers.

use super::Module;
use crate::{Result, Tensor};
use candle_core::{DType, D};

pub struct RmsNorm {
    weight: candle_core::Tensor,
    eps: f64,
}

impl RmsNorm {
    pub fn new(weight: candle_core::Tensor, eps: f64) -> Self {
        Self { weight, eps }
    }

    pub fn load(size: usize, eps: f64, vb: candle_nn::VarBuilder) -> Result<Self> {
        let weight = vb.get_with_hints(size, "weight", candle_nn::Init::Const(1.0))?;
        Ok(Self { weight, eps })
    }

    /// Load Gemma/Gemma2-style RMSNorm where the effective scale is `(1.0 + weight)`.
    /// Shifting at load time gives zero runtime overhead in `forward_candle`.
    pub fn load_gemma(size: usize, eps: f64, vb: candle_nn::VarBuilder) -> Result<Self> {
        let raw = vb.get_with_hints(size, "weight", candle_nn::Init::Const(0.0))?;
        let weight = (raw + 1.0)?;
        Ok(Self { weight, eps })
    }

    pub fn weight(&self) -> &candle_core::Tensor {
        &self.weight
    }

    pub fn forward_candle(&self, x: &candle_core::Tensor) -> Result<candle_core::Tensor> {
        let dtype = x.dtype();
        let x_f32 = x.to_dtype(DType::F32)?;
        let variance = x_f32.sqr()?.mean_keepdim(D::Minus1)?;
        let x_norm = x_f32.broadcast_div(&(variance + self.eps)?.sqrt()?)?;
        let out = x_norm.to_dtype(dtype)?.broadcast_mul(&self.weight)?;
        Ok(out)
    }
}

impl Module for RmsNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(Tensor::from_candle(self.forward_candle(&x.inner)?))
    }
}

pub struct LayerNorm {
    weight: candle_core::Tensor,
    bias: candle_core::Tensor,
    eps: f64,
}

impl LayerNorm {
    pub fn load(size: usize, eps: f64, vb: candle_nn::VarBuilder) -> Result<Self> {
        let weight = vb.get_with_hints(size, "weight", candle_nn::Init::Const(1.0))?;
        let bias = vb.get_with_hints(size, "bias", candle_nn::Init::Const(0.0))?;
        Ok(Self { weight, bias, eps })
    }

    pub fn forward_candle(&self, x: &candle_core::Tensor) -> Result<candle_core::Tensor> {
        let dtype = x.dtype();
        let x_f32 = x.to_dtype(DType::F32)?;
        let mean = x_f32.mean_keepdim(D::Minus1)?;
        let centered = x_f32.broadcast_sub(&mean)?;
        let var = centered.sqr()?.mean_keepdim(D::Minus1)?;
        let norm = centered.broadcast_div(&(var + self.eps)?.sqrt()?)?;
        let out = norm
            .to_dtype(dtype)?
            .broadcast_mul(&self.weight)?
            .broadcast_add(&self.bias)?;
        Ok(out)
    }
}

impl Module for LayerNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(Tensor::from_candle(self.forward_candle(&x.inner)?))
    }
}
