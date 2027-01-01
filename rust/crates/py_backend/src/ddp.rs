//! Host-staged Data-Parallel (DDP) helpers for LoRA fine-tuning.
//!
//! Because LoRA trains only a small fraction of parameters (typically a few MB),
//! staging gradients through host RAM in `f32` and averaging across ranks avoids
//! external NCCL C dependencies while scaling cleanly across PCIe multi-GPU hosts.

use candle_core::{DType as CandleDType, Device as CandleDevice, Result as CandleResult, Tensor as CandleTensor};
use models::CausalLM;
use rt_core::RtError;
use std::path::Path;

/// Returns the sequence index assigned to `rank` for `(step, micro)` so every
/// rank consumes disjoint training sequences in lockstep.
pub fn shard_seq_idx(
    step: usize,
    eff_accum: usize,
    micro: usize,
    rank: usize,
    world_size: usize,
    train_count: usize,
) -> usize {
    let denom = train_count.max(1);
    let global_micro = (step * eff_accum + micro) * world_size.max(1) + rank;
    global_micro % denom
}

/// Computes the element-wise mean of LoRA gradients across all ranks using host
/// `f32` accumulation, returning tensors on `primary_device` with their original dtype.
pub fn all_reduce_mean(
    per_rank_grads: &[Vec<Option<CandleTensor>>],
    primary_device: &CandleDevice,
) -> CandleResult<Vec<Option<CandleTensor>>> {
    let world_size = per_rank_grads.len();
    if world_size == 0 {
        return Ok(Vec::new());
    }
    let num_params = per_rank_grads[0].len();
    let inv_world = 1.0 / (world_size as f64);
    let mut reduced = Vec::with_capacity(num_params);

    for p in 0..num_params {
        let mut sum_cpu: Option<CandleTensor> = None;
        let mut orig_dtype: Option<CandleDType> = None;

        for rank_grads in per_rank_grads {
            if let Some(grad) = &rank_grads[p] {
                if orig_dtype.is_none() {
                    orig_dtype = Some(grad.dtype());
                }
                let g_cpu = grad
                    .to_dtype(CandleDType::F32)?
                    .to_device(&CandleDevice::Cpu)?;
                sum_cpu = Some(match sum_cpu.take() {
                    Some(prev) => prev.add(&g_cpu)?,
                    None => g_cpu,
                });
            }
        }

        let out = match sum_cpu {
            Some(total) => {
                let mean_cpu = total.affine(inv_world, 0.0)?;
                let target_dtype = orig_dtype.unwrap_or(CandleDType::F32);
                Some(mean_cpu.to_dtype(target_dtype)?.to_device(primary_device)?)
            }
            None => None,
        };
        reduced.push(out);
    }

    Ok(reduced)
}

/// Synchronizes LoRA adapter parameters from `src` (rank 0) to every replica in
/// `replicas` via a temporary safetensors file so all ranks stay identical after
/// each optimizer step.
pub fn broadcast_lora_weights(
    src: &dyn CausalLM,
    replicas: &mut [Box<dyn CausalLM>],
    sync_path: &Path,
) -> Result<(), RtError> {
    if replicas.is_empty() {
        return Ok(());
    }
    src.save_lora_safetensors(sync_path)?;
    let mut first_err: Option<RtError> = None;
    for replica in replicas.iter_mut() {
        if let Err(err) = replica.load_lora_safetensors(sync_path) {
            first_err = Some(err);
            break;
        }
    }
    let _ = std::fs::remove_file(sync_path);
    match first_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_seq_idx_disjoint_across_ranks() {
        let a = shard_seq_idx(0, 2, 0, 0, 2, 100);
        let b = shard_seq_idx(0, 2, 0, 1, 2, 100);
        let c = shard_seq_idx(0, 2, 1, 0, 2, 100);
        let d = shard_seq_idx(0, 2, 1, 1, 2, 100);
        assert_eq!((a, b, c, d), (0, 1, 2, 3));
    }

    #[test]
    fn all_reduce_mean_averages_ranks() -> CandleResult<()> {
        let cpu = CandleDevice::Cpu;
        let r0 = vec![Some(CandleTensor::from_vec(vec![2.0f32, 4.0], &[2], &cpu)?), None];
        let r1 = vec![Some(CandleTensor::from_vec(vec![6.0f32, 8.0], &[2], &cpu)?), None];
        let avg = all_reduce_mean(&[r0, r1], &cpu)?;
        assert_eq!(avg.len(), 2);
        let vals = avg[0].as_ref().unwrap().to_vec1::<f32>()?;
        assert_eq!(vals, vec![4.0, 6.0]);
        assert!(avg[1].is_none());
        Ok(())
    }
}
