//! Group Relative Policy Optimization (GRPO) math helpers.
//! No separate Critic/Value network required — works directly from group reward scores.

use crate::{Result, RtError};
use candle_core::{DType, Tensor};

/// Computes normalized group advantages:
/// `A_i = (r_i - mean(r)) / (std(r) + eps)`
pub fn compute_advantages(rewards: &[f32], eps: f32) -> Vec<f32> {
    if rewards.is_empty() {
        return Vec::new();
    }
    let n = rewards.len() as f32;
    let mean = rewards.iter().sum::<f32>() / n;
    let var = rewards.iter().map(|r| (r - mean) * (r - mean)).sum::<f32>() / n;
    let std = var.sqrt();
    let denom = std + eps.max(1e-8);
    rewards.iter().map(|r| (r - mean) / denom).collect()
}

/// Computes differentiable GRPO surrogate loss with quadratic KL penalty:
/// `loss = mean(-A_i * log_prob_i + 0.5 * kl_beta * (ref_log_prob_i - log_prob_i)^2)`
///
/// Operates on `candle_core::Tensor` so gradients flow through `log_probs`.
/// Rejects mismatched shapes/lengths instead of truncating silently.
pub fn grpo_surrogate_loss(
    log_probs: &Tensor,
    ref_log_probs: &Tensor,
    advantages: &Tensor,
    kl_beta: f64,
) -> Result<Tensor> {
    if log_probs.dims() != ref_log_probs.dims() || log_probs.dims() != advantages.dims() {
        return Err(RtError::InvalidArg(format!(
            "GRPO tensor shape mismatch: log_probs={:?}, ref_log_probs={:?}, advantages={:?}",
            log_probs.dims(),
            ref_log_probs.dims(),
            advantages.dims()
        )));
    }
    if log_probs.elem_count() == 0 {
        return Err(RtError::InvalidArg(
            "GRPO input tensors must not be empty".to_string(),
        ));
    }

    let lp = log_probs.to_dtype(DType::F32)?;
    let ref_lp = ref_log_probs.to_dtype(DType::F32)?;
    let adv = advantages.to_dtype(DType::F32)?;

    let pg = (lp.mul(&adv)?).neg()?;
    let diff = ref_lp.sub(&lp)?;
    let kl = diff.sqr()?.affine(0.5 * kl_beta, 0.0)?;
    Ok(pg.add(&kl)?.mean_all()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Var};

    #[test]
    fn grpo_loss_rejects_mismatched_lengths() {
        let dev = Device::Cpu;
        let lp = Tensor::from_vec(vec![-1.0f32, -2.0], 2, &dev).unwrap();
        let ref_lp = Tensor::from_vec(vec![-1.0f32], 1, &dev).unwrap();
        let adv = Tensor::from_vec(vec![1.0f32, -1.0], 2, &dev).unwrap();
        assert!(grpo_surrogate_loss(&lp, &ref_lp, &adv, 0.1).is_err());
    }

    #[test]
    fn grpo_loss_passes_gradients() {
        let dev = Device::Cpu;
        let lp = Var::from_slice(&[-1.0f32, -2.0], 2, &dev).unwrap();
        let ref_lp = Tensor::from_vec(vec![-1.0f32, -2.0], 2, &dev).unwrap();
        let adv = Tensor::from_vec(vec![1.0f32, -1.0], 2, &dev).unwrap();

        let loss = grpo_surrogate_loss(lp.as_tensor(), &ref_lp, &adv, 0.2).unwrap();
        let grads = loss.backward().unwrap();
        let g = grads.get(&lp).expect("gradient for log_probs missing").to_vec1::<f32>().unwrap();
        // At lp == ref_lp, d/dlp_i = -A_i / N -> [-0.5, +0.5].
        assert!((g[0] + 0.5).abs() < 1e-5, "got {}", g[0]);
        assert!((g[1] - 0.5).abs() < 1e-5, "got {}", g[1]);
    }
}
