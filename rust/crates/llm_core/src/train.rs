//! Day 3 & Day 4: Resumable 10M GPU training loop (`candle` CUDA FP16 + loss scaling),
//! safetensors checkpointing, and JSONL telemetry for `python/dashboard.py`.

use std::path::PathBuf;

/// CLI-parsed configuration for `ttb-train lm-train`.
#[derive(Clone, Debug)]
pub struct LmTrainConfig {
    pub train_shard: PathBuf,
    pub val_shard: Option<PathBuf>,
    pub out_dir: PathBuf,
    pub resume: bool,
    pub steps: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub peak_lr: f64,
    pub min_lr: f64,
    pub warmup_steps: usize,
    pub weight_decay: f64,
    pub grad_clip: f64,
    pub log_every: usize,
    pub save_every: usize,
    pub seed: u64,
    pub device: String,
}

impl Default for LmTrainConfig {
    fn default() -> Self {
        Self {
            train_shard: PathBuf::from("data/prepared/train_shard_000.bin"),
            val_shard: None,
            out_dir: PathBuf::from("runs/lm_10m"),
            resume: false,
            steps: 1000,
            batch_size: 8,
            seq_len: 256,
            peak_lr: 6e-4,
            min_lr: 6e-5,
            warmup_steps: 50,
            weight_decay: 0.1,
            grad_clip: 1.0,
            log_every: 10,
            save_every: 200,
            seed: 42,
            device: "cuda".to_string(),
        }
    }
}

/// Dynamic loss scaler for FP16 training on Tesla T4 (SM 7.5, no BF16).
///
/// `scale` multiplies the loss before backward so small FP16 gradients do not underflow;
/// the gradients are divided by the same `scale` again before the optimizer step (see
/// `guard::guard_and_unscale`). The scale never drops below `min_scale`, which is the
/// stability floor: a run that still overflows at that floor is diverging, not under-scaled.
#[derive(Clone, Debug)]
pub struct LossScaler {
    pub scale: f64,
    pub min_scale: f64,
    pub max_scale: f64,
    pub growth_factor: f64,
    pub backoff_factor: f64,
    pub growth_interval: usize,
    pub steps_since_overflow: usize,
    pub overflows: usize,
}

impl Default for LossScaler {
    fn default() -> Self {
        Self {
            scale: 4096.0,
            min_scale: 128.0,
            max_scale: 65536.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 200,
            steps_since_overflow: 0,
            overflows: 0,
        }
    }
}

impl LossScaler {
    /// Back off on overflow (never below `min_scale`); grow after `growth_interval` clean steps.
    pub fn update(&mut self, found_inf: bool) {
        if found_inf {
            self.scale = (self.scale * self.backoff_factor).max(self.min_scale);
            self.steps_since_overflow = 0;
            self.overflows += 1;
        } else {
            self.steps_since_overflow += 1;
            if self.steps_since_overflow >= self.growth_interval {
                self.scale = (self.scale * self.growth_factor).min(self.max_scale);
                self.steps_since_overflow = 0;
            }
        }
    }
}

#[cfg(test)]
mod scaler_tests {
    use super::LossScaler;

    #[test]
    fn scale_backs_off_to_floor_and_grows_back() {
        let mut s = LossScaler { growth_interval: 2, ..LossScaler::default() };
        for _ in 0..20 {
            s.update(true);
        }
        assert_eq!(s.scale, 128.0, "scale must never fall below the stability floor");
        s.update(false);
        s.update(false);
        assert_eq!(s.scale, 256.0);
        assert_eq!(s.overflows, 20);
    }
}

/// Deterministic batcher over a flat `u32` token shard.
pub struct ShardBatcher<'a> {
    tokens: &'a [u32],
    pub offset: usize,
}

impl<'a> ShardBatcher<'a> {
    pub fn new(tokens: &'a [u32], offset: usize) -> Self {
        Self {
            tokens,
            offset: offset % tokens.len().max(1),
        }
    }

    /// Produces flattened `(inputs, targets)` of length `batch_size * seq_len`.
    pub fn next_batch(&mut self, batch_size: usize, seq_len: usize) -> (Vec<u32>, Vec<u32>) {
        let n = self.tokens.len();
        let cap = batch_size * seq_len;
        let mut x = Vec::with_capacity(cap);
        let mut y = Vec::with_capacity(cap);
        for _ in 0..batch_size {
            for t in 0..seq_len {
                let idx = (self.offset + t) % n;
                let nxt = (idx + 1) % n;
                x.push(self.tokens[idx]);
                y.push(self.tokens[nxt]);
            }
            self.offset = (self.offset + seq_len) % n;
        }
        (x, y)
    }
}

/// Gradient guard shared by `lm-train` and `qwen-train`.
///
/// Order of operations for one optimizer step (all on-device, no host round-trip per tensor):
///   1. divide each gradient by the loss scale (in F32, to avoid FP16 underflow),
///   2. reject the step if any gradient is NaN/Inf, leaving weights untouched,
///   3. clip the global L2 norm to `clip` (0 disables clipping).
#[cfg(feature = "candle")]
pub mod guard {
    use candle_core::backprop::GradStore;
    use candle_core::{DType, Result, Tensor, Var};

    #[derive(Debug, Clone, PartialEq)]
    pub enum GuardOutcome {
        /// Gradients are finite and unscaled; the optimizer may step with `grad_norm` (pre-clip).
        Step { grad_norm: f64 },
        /// The update must be skipped; the reason is recorded in telemetry.
        Skip { reason: &'static str },
    }

    pub fn guard_and_unscale(
        vars: &[Var],
        grads: &mut GradStore,
        scale: f64,
        clip: f64,
    ) -> Result<GuardOutcome> {
        let inv = 1.0 / scale.max(f64::MIN_POSITIVE);
        let mut sq_sum = 0f64;
        let mut kept: Vec<(Tensor, Tensor)> = Vec::with_capacity(vars.len());
        for v in vars {
            let t: &Tensor = v;
            let Some(g) = grads.remove(t) else { continue };
            let g = g.to_dtype(DType::F32)?.affine(inv, 0.0)?;
            let s = g.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
            if !s.is_finite() {
                return Ok(GuardOutcome::Skip { reason: "non-finite gradient" });
            }
            sq_sum += s;
            kept.push((t.clone(), g));
        }
        if kept.is_empty() {
            return Ok(GuardOutcome::Skip { reason: "no gradients" });
        }
        let norm = sq_sum.sqrt();
        let coef = if clip > 0.0 && norm > clip { clip / norm } else { 1.0 };
        for (t, g) in kept {
            let g = if coef < 1.0 { g.affine(coef, 0.0)? } else { g };
            let g = g.to_dtype(t.dtype())?;
            let _ = grads.insert(&t, g);
        }
        Ok(GuardOutcome::Step { grad_norm: norm })
    }
}

#[cfg(feature = "candle")]
pub fn run_lm_train(cfg: &LmTrainConfig) -> Result<(), String> {
    use crate::model::{cross_entropy_loss_f32, Transformer10M};
    use crate::{cosine_lr, read_u32_shard_checked, ModelSpec, ResumeState};
    use candle_core::{DType, Device, Tensor};
    use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
    use std::fs::{self, OpenOptions};
    use std::io::Write;
    use std::time::Instant;

    fs::create_dir_all(&cfg.out_dir).map_err(|e| format!("create out_dir: {e}"))?;
    let ckpt_path = cfg.out_dir.join("model.safetensors");
    let state_path = cfg.out_dir.join("resume_state.json");
    let tel_path = cfg.out_dir.join("telemetry.jsonl");

    let dev = match cfg.device.as_str() {
        "cuda" | "gpu" => {
            #[cfg(feature = "cuda")]
            {
                Device::new_cuda(0).map_err(|e| format!("cuda init failed: {e}"))?
            }
            #[cfg(not(feature = "cuda"))]
            {
                return Err(
                    "GPU requested, but binary was built without `--features cuda`. \
                     Rebuild with `cargo build --release --features cuda` on Kaggle T4."
                        .to_string(),
                );
            }
        }
        "cpu" => Device::Cpu,
        other => return Err(format!("unknown device '{other}' (expected cuda|gpu|cpu)")),
    };

    // Strict T4 precision: FP16 on CUDA, F32 on CPU fallback.
    let dtype = if dev.is_cuda() { DType::F16 } else { DType::F32 };
    let spec = ModelSpec::spec_10m();
    let tokens = read_u32_shard_checked(&cfg.train_shard, spec.vocab_size, cfg.seq_len + 2)
        .map_err(|e| format!("read train shard {}: {e}", cfg.train_shard.display()))?;
    if tokens.len() <= cfg.seq_len + 1 {
        return Err("train shard is too small for seq_len".to_string());
    }
    let val_tokens = match &cfg.val_shard {
        Some(p) => Some(
            read_u32_shard_checked(p, spec.vocab_size, cfg.seq_len + 2)
                .map_err(|e| format!("read val shard: {e}"))?,
        ),
        None => None,
    };

    let mut resume_state = if cfg.resume && state_path.exists() {
        let raw = fs::read_to_string(&state_path).map_err(|e| format!("read resume_state: {e}"))?;
        ResumeState::from_json(&raw).ok_or_else(|| "invalid resume_state.json".to_string())?
    } else {
        ResumeState {
            step: 0,
            data_offset: 0,
            seed: cfg.seed,
            num_layers: spec.num_layers,
        }
    };

    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, dtype, &dev);
    let model = Transformer10M::load(spec.clone(), vb, dtype, &dev)
        .map_err(|e| format!("model init failed: {e}"))?;

    if cfg.resume && ckpt_path.exists() {
        varmap
            .load(&ckpt_path)
            .map_err(|e| format!("load checkpoint {}: {e}", ckpt_path.display()))?;
    }

    let vars = varmap.all_vars();
    let mut opt = AdamW::new(
        vars.clone(),
        ParamsAdamW {
            lr: cfg.peak_lr,
            weight_decay: cfg.weight_decay,
            ..Default::default()
        },
    )
    .map_err(|e| format!("adamw init failed: {e}"))?;

    let mut scaler = LossScaler::default();
    let mut batcher = ShardBatcher::new(&tokens, resume_state.data_offset);
    let mut tel = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&tel_path)
        .map_err(|e| format!("open telemetry.jsonl: {e}"))?;

    let t0 = Instant::now();
    let start_step = resume_state.step;
    let end_step = start_step + cfg.steps;
    let total_steps = end_step.max(1);

    for step in start_step..end_step {
        let lr = cosine_lr(step, total_steps, cfg.warmup_steps, cfg.peak_lr, cfg.min_lr);
        opt.set_learning_rate(lr);

        let (x_vec, y_vec) = batcher.next_batch(cfg.batch_size, cfg.seq_len);
        let x = Tensor::from_vec(x_vec, (cfg.batch_size, cfg.seq_len), &dev)
            .map_err(|e| format!("tensor x: {e}"))?;
        let y = Tensor::from_vec(y_vec, (cfg.batch_size, cfg.seq_len), &dev)
            .map_err(|e| format!("tensor y: {e}"))?;

        let logits = model.forward(&x).map_err(|e| format!("forward: {e}"))?;
        let loss = cross_entropy_loss_f32(&logits, &y).map_err(|e| format!("loss: {e}"))?;
        let loss_val = loss.to_scalar::<f32>().map_err(|e| format!("loss scalar: {e}"))?;
        let mut skip_reason: Option<&'static str> = None;
        if !loss_val.is_finite() {
            skip_reason = Some("non-finite loss");
        } else {
            let scaled = loss.affine(scaler.scale, 0.0).map_err(|e| format!("scale loss: {e}"))?;
            let mut grads = scaled.backward().map_err(|e| format!("backward: {e}"))?;
            match guard::guard_and_unscale(&vars, &mut grads, scaler.scale, cfg.grad_clip)
                .map_err(|e| format!("grad guard: {e}"))?
            {
                guard::GuardOutcome::Step { .. } => {
                    opt.step(&grads).map_err(|e| format!("opt step: {e}"))?;
                }
                guard::GuardOutcome::Skip { reason } => skip_reason = Some(reason),
            }
        }
        let skipped = skip_reason.is_some();
        scaler.update(skipped);
        if let Some(reason) = skip_reason {
            xdp_logging::warn!("[GUARD] lm step {}: update skipped ({reason})", step + 1);
        }

        let next_step = step + 1;
        resume_state.step = next_step;
        resume_state.data_offset = batcher.offset;

        if next_step % cfg.log_every == 0 || next_step == end_step {
            let val_loss = if let Some(vt) = &val_tokens {
                if vt.len() > cfg.seq_len + 1 {
                    let mut vb_iter = ShardBatcher::new(vt, 0);
                    let (vx, vy) = vb_iter.next_batch(1, cfg.seq_len);
                    let vx_t = Tensor::from_vec(vx, (1, cfg.seq_len), &dev).ok();
                    let vy_t = Tensor::from_vec(vy, (1, cfg.seq_len), &dev).ok();
                    match (vx_t, vy_t) {
                        (Some(vx_t), Some(vy_t)) => model
                            .forward(&vx_t)
                            .and_then(|l| cross_entropy_loss_f32(&l, &vy_t))
                            .and_then(|v| v.to_scalar::<f32>())
                            .ok(),
                        _ => None,
                    }
                } else {
                    None
                }
            } else {
                None
            };

            let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
            let done = (next_step - start_step) as f64;
            let tok_per_s = done * (cfg.batch_size * cfg.seq_len) as f64 / elapsed;
            let val_json = match val_loss {
                Some(v) if v.is_finite() => format!("{v:.6}"),
                _ => "null".to_string(),
            };
            let train_json = if loss_val.is_finite() { format!("{loss_val:.6}") } else { "null".to_string() };
            let line = format!(
                "{{\"type\":\"lm_step\",\"step\":{next_step},\"rollback\":{skipped},\"device_fallback\":false,\"train_loss\":{train_json},\"val_loss\":{val_json},\"lr\":{lr:.8},\"tok_per_s\":{tok_per_s:.1},\"loss_scale\":{:.1},\"dtype\":\"{}\",\"device\":\"{}\",\"num_layers\":{}}}\n",
                scaler.scale,
                if dev.is_cuda() { "f16" } else { "f32" },
                if dev.is_cuda() { "cuda:0" } else { "cpu" },
                spec.num_layers
            );
            tel.write_all(line.as_bytes()).map_err(|e| format!("write telemetry: {e}"))?;
            xdp_logging::print!("{line}");
        }

        if next_step % cfg.save_every == 0 || next_step == end_step {
            varmap
                .save(&ckpt_path)
                .map_err(|e| format!("save checkpoint {}: {e}", ckpt_path.display()))?;
            fs::write(&state_path, resume_state.to_json())
                .map_err(|e| format!("save resume_state.json: {e}"))?;
        }
    }

    Ok(())
}

/// Stub when compiled without `--features candle` / `--features cuda`.
#[cfg(not(feature = "candle"))]
pub fn run_lm_train(_cfg: &LmTrainConfig) -> Result<(), String> {
    Err(
        "lm-train requires the candle GPU backend. Compile on Kaggle T4 with: \
         cargo build --release --bin ttb-train --features cuda"
            .to_string(),
    )
}
