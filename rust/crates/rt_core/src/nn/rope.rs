//! Generic Rotary Position Embedding (RoPE).

use crate::{DType, Device, Result, RtError};

pub struct RotaryEmbedding {
    cos: candle_core::Tensor,
    sin: candle_core::Tensor,
    head_dim: usize,
    max_seq_len: usize,
}

impl RotaryEmbedding {
    pub fn new(
        head_dim: usize,
        max_seq_len: usize,
        theta: f64,
        _dtype: DType,
        device: Device,
        rope_scaling: Option<&str>,
    ) -> Result<Self> {
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err(RtError::InvalidArg(format!(
                "RoPE head_dim must be a positive even number, got {head_dim}"
            )));
        }
        let dev = device.to_candle()?;

        // NTK RoPE scaling: extend context by rescaling theta.
        // theta_new = theta * (scale_factor ^ (dim / (dim - 2)))
        let mut effective_theta = theta;
        if let Some(method) = rope_scaling {
            if method.eq_ignore_ascii_case("ntk") && max_seq_len > 2048 {
                let scale_factor = max_seq_len as f64 / 2048.0;
                let dim_exp = head_dim as f64 / (head_dim as f64 - 2.0);
                effective_theta = theta * scale_factor.powf(dim_exp);
                println!(
                    "[NTK-RoPE] scaling theta {} -> {} (scale_factor={:.2}, max_seq={})",
                    theta, effective_theta, scale_factor, max_seq_len
                );
            } else if method.eq_ignore_ascii_case("linear") && max_seq_len > 2048 {
                let scale_factor = max_seq_len as f64 / 2048.0;
                effective_theta = theta * scale_factor;
                println!(
                    "[NTK-RoPE] linear scaling theta {} -> {} (scale_factor={:.2})",
                    theta, effective_theta, scale_factor
                );
            }
        }

        let inv_freq: Vec<f32> = (0..head_dim)
            .step_by(2)
            .map(|i| 1f32 / (effective_theta.powf(i as f64 / head_dim as f64) as f32))
            .collect();
        let inv_len = inv_freq.len();
        let inv_freq = candle_core::Tensor::from_vec(inv_freq, (1, inv_len), &dev)?
            .to_dtype(candle_core::DType::F32)?;
        let t = candle_core::Tensor::arange(0u32, max_seq_len as u32, &dev)?
            .to_dtype(candle_core::DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        // Keep cos/sin in F32 for accurate rotation even on FP16/BF16 models.
        let cos = freqs.cos()?.to_dtype(candle_core::DType::F32)?;
        let sin = freqs.sin()?.to_dtype(candle_core::DType::F32)?;
        Ok(Self {
            cos,
            sin,
            head_dim,
            max_seq_len,
        })
    }

    /// Apply rotary embedding to `x` of shape `[batch, heads, seq_len, head_dim]`.
    /// Computes rotation in F32 and casts back to `x.dtype()`.
    pub fn apply(&self, x: &candle_core::Tensor) -> Result<candle_core::Tensor> {
        self.apply_at(x, 0)
    }

    /// Apply rotary embedding starting at position offset `start_pos` (for KV-cache decoding).
    pub fn apply_at(
        &self,
        x: &candle_core::Tensor,
        start_pos: usize,
    ) -> Result<candle_core::Tensor> {
        let (_b, _h, seq_len, d) = x.dims4()?;
        if d != self.head_dim {
            return Err(RtError::InvalidArg(format!(
                "RoPE head_dim mismatch: x has {d}, expected {}",
                self.head_dim
            )));
        }
        if start_pos + seq_len > self.max_seq_len {
            return Err(RtError::InvalidArg(format!(
                "RoPE range [{start_pos}..{}) exceeds max_seq_len {}",
                start_pos + seq_len,
                self.max_seq_len
            )));
        }
        let orig_dtype = x.dtype();
        let x_f32 = x.to_dtype(candle_core::DType::F32)?;
        let half = d / 2;
        let cos = self
            .cos
            .narrow(0, start_pos, seq_len)?
            .unsqueeze(0)?
            .unsqueeze(0)?;
        let sin = self
            .sin
            .narrow(0, start_pos, seq_len)?
            .unsqueeze(0)?
            .unsqueeze(0)?;
        let x1 = x_f32.narrow(3, 0, half)?;
        let x2 = x_f32.narrow(3, half, half)?;
        let y1 = x1.broadcast_mul(&cos)?.broadcast_sub(&x2.broadcast_mul(&sin)?)?;
        let y2 = x1.broadcast_mul(&sin)?.broadcast_add(&x2.broadcast_mul(&cos)?)?;
        Ok(candle_core::Tensor::cat(&[&y1, &y2], 3)?.to_dtype(orig_dtype)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_rejects_odd_head_dim() {
        assert!(RotaryEmbedding::new(7, 16, 10_000.0, DType::F32, Device::Cpu, None).is_err());
    }

    #[test]
    fn rope_preserves_dtype_and_rejects_bad_dims() {
        let rope = RotaryEmbedding::new(4, 8, 10_000.0, DType::F16, Device::Cpu, None).unwrap();
        let x = candle_core::Tensor::ones((1, 2, 4, 4), candle_core::DType::F16, &candle_core::Device::Cpu).unwrap();
        let y = rope.apply(&x).unwrap();
        assert_eq!(y.dtype(), candle_core::DType::F16);
        assert_eq!(y.dims(), &[1, 2, 4, 4]);

        let bad_d = candle_core::Tensor::ones((1, 2, 4, 6), candle_core::DType::F32, &candle_core::Device::Cpu).unwrap();
        assert!(rope.apply(&bad_d).is_err());
    }
}
