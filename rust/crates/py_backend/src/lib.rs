//! `py_backend`: PyO3 bindings exposing `rt_core` and `models` as `mymodel._C`.

use models::{CausalLM, ModelRegistry};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use rt_core::optim::{AdamW, AdaptiveScheduler, CosineScheduler, GradScaler};
use rt_core::{DType, Device, RtError, Tensor};
use std::path::Path;

fn to_py_err(err: RtError) -> PyErr {
    let msg = err.to_string();
    let lower = msg.to_ascii_lowercase();
    let hint = if lower.contains("out_of_memory") || lower.contains("out of memory") {
        "Hint: Free GPU memory (`pkill -9 -f mm.train && nvidia-smi`) or reduce `seq_len` (e.g. `seq_len=256`)."
    } else if lower.contains("cuda_error_invalid_value")
        || lower.contains("cuda_error_operating_system")
    {
        "Hint: Reset CUDA context (restart runtime/session) and avoid importing PyTorch CUDA before `mymodel`."
    } else if lower.contains("no .safetensors") || lower.contains("config.json") {
        "Hint: Verify `model_dir` contains `config.json` and `*.safetensors` (or download it with `huggingface_hub.snapshot_download`)."
    } else if lower.contains("shard") || lower.contains("no such file") {
        "Hint: Build the token shard first: `python3 scripts/prepare_cpu.py --datasets <org/repo>`."
    } else if lower.contains("nan") || lower.contains("inf") || lower.contains("non-finite") {
        "Hint: Lower the learning rate (e.g. `lr=5e-5`), increase warmup, or resume from the last valid `checkpoint-<step>/adapter.safetensors`."
    } else if lower.contains("unknown dtype") || lower.contains("unknown device") {
        "Hint: Valid devices: `cpu`, `cuda`, `cuda:0`, `metal`. Valid dtypes: `f32`, `f16`, `bf16`, `i64`, `u32`."
    } else {
        "Hint: Check `nvidia-smi` and run with a smaller `seq_len` or `steps=1` to isolate the issue."
    };
    PyRuntimeError::new_err(format!("{msg}\n{hint}"))
}

#[pyclass(name = "Device")]
#[derive(Clone, Debug)]
pub struct PyDevice {
    pub inner: Device,
}

#[pymethods]
impl PyDevice {
    #[staticmethod]
    fn cpu() -> Self {
        Self { inner: Device::Cpu }
    }

    #[staticmethod]
    #[pyo3(signature = (index=0))]
    fn cuda(index: usize) -> Self {
        Self {
            inner: Device::Cuda(index),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (index=0))]
    fn metal(index: usize) -> Self {
        Self {
            inner: Device::Metal(index),
        }
    }

    #[staticmethod]
    fn parse(s: &str) -> PyResult<Self> {
        Ok(Self {
            inner: Device::parse(s).map_err(to_py_err)?,
        })
    }

    fn __repr__(&self) -> String {
        format!("Device('{}')", self.inner.name())
    }
}

#[pyclass(name = "Tensor")]
#[derive(Clone, Debug)]
pub struct PyTensor {
    pub inner: Tensor,
}

#[pymethods]
impl PyTensor {
    #[staticmethod]
    #[pyo3(signature = (shape, dtype="f32", device="cpu"))]
    fn zeros(shape: Vec<usize>, dtype: &str, device: &str) -> PyResult<Self> {
        let dt = DType::parse(dtype).map_err(to_py_err)?;
        let dev = Device::parse(device).map_err(to_py_err)?;
        Ok(Self {
            inner: Tensor::zeros(&shape, dt, dev).map_err(to_py_err)?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (shape, dtype="f32", device="cpu"))]
    fn ones(shape: Vec<usize>, dtype: &str, device: &str) -> PyResult<Self> {
        let dt = DType::parse(dtype).map_err(to_py_err)?;
        let dev = Device::parse(device).map_err(to_py_err)?;
        Ok(Self {
            inner: Tensor::ones(&shape, dt, dev).map_err(to_py_err)?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (shape, mean=0.0, std=1.0, device="cpu"))]
    fn randn(shape: Vec<usize>, mean: f32, std: f32, device: &str) -> PyResult<Self> {
        let dev = Device::parse(device).map_err(to_py_err)?;
        Ok(Self {
            inner: Tensor::randn(&shape, mean, std, dev).map_err(to_py_err)?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (data, shape, device="cpu"))]
    fn from_f32(data: Vec<f32>, shape: Vec<usize>, device: &str) -> PyResult<Self> {
        let dev = Device::parse(device).map_err(to_py_err)?;
        Ok(Self {
            inner: Tensor::from_f32(data, &shape, dev).map_err(to_py_err)?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (data, shape, device="cpu"))]
    fn from_u32(data: Vec<u32>, shape: Vec<usize>, device: &str) -> PyResult<Self> {
        let dev = Device::parse(device).map_err(to_py_err)?;
        Ok(Self {
            inner: Tensor::from_u32(data, &shape, dev).map_err(to_py_err)?,
        })
    }

    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.inner.shape()
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.inner.dtype().name()
    }

    fn to_dtype(&self, dtype: &str) -> PyResult<Self> {
        let dt = DType::parse(dtype).map_err(to_py_err)?;
        Ok(Self {
            inner: self.inner.to_dtype(dt).map_err(to_py_err)?,
        })
    }

    fn to_device(&self, device: &str) -> PyResult<Self> {
        let dev = Device::parse(device).map_err(to_py_err)?;
        Ok(Self {
            inner: self.inner.to_device(dev).map_err(to_py_err)?,
        })
    }

    fn reshape(&self, shape: Vec<usize>) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.reshape(&shape).map_err(to_py_err)?,
        })
    }

    fn transpose(&self, dim0: usize, dim1: usize) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.transpose(dim0, dim1).map_err(to_py_err)?,
        })
    }

    fn add(&self, other: &Self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.add(&other.inner).map_err(to_py_err)?,
        })
    }

    fn sub(&self, other: &Self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.sub(&other.inner).map_err(to_py_err)?,
        })
    }

    fn mul(&self, other: &Self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.mul(&other.inner).map_err(to_py_err)?,
        })
    }

    fn matmul(&self, other: &Self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.matmul(&other.inner).map_err(to_py_err)?,
        })
    }

    fn silu(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.silu().map_err(to_py_err)?,
        })
    }

    fn gelu(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.gelu().map_err(to_py_err)?,
        })
    }

    fn softmax_last_dim(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.softmax_last_dim().map_err(to_py_err)?,
        })
    }

    fn mean_all(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.mean_all().map_err(to_py_err)?,
        })
    }

    fn item(&self) -> PyResult<f32> {
        self.inner.item_f32().map_err(to_py_err)
    }

    fn to_list(&self) -> PyResult<Vec<f32>> {
        self.inner.to_vec_f32().map_err(to_py_err)
    }

    #[staticmethod]
    fn cross_entropy(logits: &Self, targets: &Self) -> PyResult<Self> {
        Ok(Self {
            inner: Tensor::cross_entropy(&logits.inner, &targets.inner).map_err(to_py_err)?,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "Tensor(shape={:?}, dtype='{}')",
            self.inner.shape(),
            self.inner.dtype().name()
        )
    }
}

#[pyclass(name = "Model", unsendable)]
pub struct PyModel {
    inner: Box<dyn CausalLM>,
    opt: Option<AdamW>,
    scaler: GradScaler,
}

#[pymethods]
impl PyModel {
    #[staticmethod]
    #[pyo3(signature = (model_dir, dtype="f16", device="cpu"))]
    fn load(model_dir: &str, dtype: &str, device: &str) -> PyResult<Self> {
        let dt = DType::parse(dtype).map_err(to_py_err)?;
        let dev = Device::parse(device).map_err(to_py_err)?;
        let inner = ModelRegistry::load(Path::new(model_dir), dt, dev).map_err(to_py_err)?;
        Ok(Self {
            inner,
            opt: None,
            scaler: GradScaler::default(),
        })
    }

    #[getter]
    fn model_type(&self) -> String {
        self.inner.config().model_type.clone()
    }

    #[getter]
    fn num_layers(&self) -> usize {
        self.inner.config().num_hidden_layers
    }

    #[getter]
    fn hidden_size(&self) -> usize {
        self.inner.config().hidden_size
    }

    fn forward(&self, input_ids: &PyTensor) -> PyResult<PyTensor> {
        let out = self.inner.forward(&input_ids.inner).map_err(to_py_err)?;
        Ok(PyTensor { inner: out })
    }

    #[pyo3(signature = (prompt_ids, max_new_tokens=64, eos_token_id=None))]
    fn generate_ids(
        &self,
        prompt_ids: Vec<u32>,
        max_new_tokens: usize,
        eos_token_id: Option<u32>,
    ) -> PyResult<Vec<u32>> {
        if prompt_ids.is_empty() {
            return Err(PyRuntimeError::new_err("prompt_ids cannot be empty"));
        }
        let dev = self
            .inner
            .trainable_vars()
            .first()
            .map(|v| {
                let d = v.as_tensor().device();
                if d.is_cuda() {
                    Device::Cuda(0)
                } else if d.is_metal() {
                    Device::Metal(0)
                } else {
                    Device::Cpu
                }
            })
            .unwrap_or(Device::Cpu);

        let mut tokens = prompt_ids;
        let max_ctx = self.inner.config().max_position_embeddings;

        for _ in 0..max_new_tokens {
            let start = tokens.len().saturating_sub(max_ctx);
            let ctx = tokens[start..].to_vec();
            let seq_len = ctx.len();
            let x = Tensor::from_u32(ctx, &[1, seq_len], dev).map_err(to_py_err)?;
            let logits = self.inner.forward(&x).map_err(to_py_err)?;
            let (_b, s, vocab) = logits.inner.dims3().map_err(|e| to_py_err(e.into()))?;
            let last_logits = logits
                .inner
                .narrow(1, s - 1, 1)
                .and_then(|t| t.reshape((vocab,)))
                .and_then(|t| t.to_dtype(rt_core::DType::F32.to_candle()))
                .map_err(|e| to_py_err(e.into()))?;
            let next_id = last_logits
                .argmax(0)
                .and_then(|t| t.to_scalar::<u32>())
                .map_err(|e| to_py_err(e.into()))?;
            tokens.push(next_id);
            if Some(next_id) == eos_token_id {
                break;
            }
        }
        Ok(tokens)
    }

    #[pyo3(signature = (targets, r=8, alpha=16.0))]
    fn inject_lora(&mut self, targets: Vec<String>, r: usize, alpha: f64) -> PyResult<usize> {
        self.inner
            .inject_lora(&targets, r, alpha)
            .map_err(to_py_err)
    }

    fn merge_lora(&mut self) -> PyResult<()> {
        self.inner.merge_lora().map_err(to_py_err)
    }

    fn save_safetensors(&self, path: &str) -> PyResult<()> {
        self.inner
            .save_safetensors(Path::new(path))
            .map_err(to_py_err)
    }

    fn save_lora_safetensors(&self, path: &str) -> PyResult<()> {
        self.inner
            .save_lora_safetensors(Path::new(path))
            .map_err(to_py_err)
    }

    fn load_lora_safetensors(&mut self, path: &str) -> PyResult<usize> {
        self.inner
            .load_lora_safetensors(Path::new(path))
            .map_err(to_py_err)
    }

    #[pyo3(signature = (lr=1e-4, weight_decay=0.01))]
    fn init_adamw(&mut self, lr: f64, weight_decay: f64) -> PyResult<usize> {
        let vars = self.inner.trainable_vars();
        let count = vars.len();
        let opt = AdamW::new(vars, lr, 0.9, 0.999, 1e-8, weight_decay).map_err(to_py_err)?;
        self.opt = Some(opt);
        Ok(count)
    }

    fn train_step(&mut self, input_ids: &PyTensor, targets: &PyTensor, lr: f64) -> PyResult<f32> {
        let logits = self.inner.forward(&input_ids.inner).map_err(to_py_err)?;
        let loss = Tensor::cross_entropy(&logits, &targets.inner).map_err(to_py_err)?;
        let loss_val = loss.item_f32().map_err(to_py_err)?;
        let mut found_inf = !loss_val.is_finite();
        if !found_inf {
            let scaled = loss
                .inner
                .affine(self.scaler.scale, 0.0)
                .map_err(|e| to_py_err(e.into()))?;
            let grads = scaled.backward().map_err(|e| to_py_err(e.into()))?;
            if let Some(opt) = self.opt.as_mut() {
                opt.set_lr(lr);
                found_inf = opt
                    .step(&grads, self.scaler.inv_scale())
                    .map_err(to_py_err)?;
            }
        }
        self.scaler.update(found_inf);
        Ok(loss_val)
    }
}

#[pyclass(name = "CosineScheduler")]
pub struct PyCosineScheduler {
    inner: CosineScheduler,
}

#[pymethods]
impl PyCosineScheduler {
    #[new]
    fn new(peak_lr: f64, min_lr: f64, warmup_steps: usize, total_steps: usize) -> Self {
        Self {
            inner: CosineScheduler::new(peak_lr, min_lr, warmup_steps, total_steps),
        }
    }

    fn lr_at(&self, step: usize) -> f64 {
        self.inner.lr_at(step)
    }
}

#[pyfunction]
fn supported_model_types() -> Vec<&'static str> {
    ModelRegistry::supported_types().to_vec()
}

#[pyfunction]
fn detect_gpus_json() -> PyResult<String> {
    let gpus = rt_core::detect_gpus();
    serde_json::to_string(&gpus).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (seq_len=512, target_tokens_per_step=4096))]
fn auto_plan_json(seq_len: usize, target_tokens_per_step: usize) -> PyResult<String> {
    let plan = rt_core::AutoPlan::compute(seq_len, target_tokens_per_step);
    serde_json::to_string(&plan).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Pure-Rust automated training loop:
/// - Auto-detects 0..N GPUs and computes `AutoPlan`
/// - Reads zero-padding packed `u32_le` `.bin` shard directly in Rust
/// - Runs forward/backward/AdamW/GradScaler/CosineLR entirely in Rust
/// - Saves rolling `checkpoint-<step>/model.safetensors` and deletes previous checkpoint
/// - Writes `telemetry.jsonl`
#[pyfunction]
#[pyo3(signature = (
    model_dir,
    data_path,
    out_dir="runs/auto",
    steps=None,
    seq_len=512,
    lr=1e-4,
    min_lr=1e-5,
    warmup_ratio=0.03,
    weight_decay=0.01,
    lora_r=8,
    lora_alpha=16.0,
    lora_targets=None,
    save_every=50,
    log_every=1,
    target_tokens_per_step=4096
))]
#[allow(clippy::too_many_arguments)]
fn train_rust(
    model_dir: &str,
    data_path: &str,
    out_dir: &str,
    steps: Option<usize>,
    seq_len: usize,
    lr: f64,
    min_lr: f64,
    warmup_ratio: f64,
    weight_decay: f64,
    lora_r: usize,
    lora_alpha: f64,
    lora_targets: Option<Vec<String>>,
    save_every: usize,
    log_every: usize,
    target_tokens_per_step: usize,
) -> PyResult<String> {
    use std::io::Write;
    use std::time::Instant;

    let plan = rt_core::AutoPlan::compute(seq_len, target_tokens_per_step);
    let dtype = DType::parse(&plan.dtype).map_err(to_py_err)?;
    let device = plan.primary_device();

    let mut shard =
        rt_core::PackedShard::from_bin(Path::new(data_path), seq_len).map_err(to_py_err)?;
    let (unique_seqs, removed_dups) = shard.dedup_sequences();
    if removed_dups > 0 {
        println!("[Dedup] kept={unique_seqs} unique sequences, removed={removed_dups} duplicates");
    }
    let total_steps = match steps {
        Some(s) if s > 0 => s,
        _ => shard.num_sequences,
    };

    let mut model = ModelRegistry::load(Path::new(model_dir), dtype, device).map_err(to_py_err)?;
    let targets = lora_targets.unwrap_or_else(|| {
        vec![
            "q_proj".to_string(),
            "k_proj".to_string(),
            "v_proj".to_string(),
            "o_proj".to_string(),
        ]
    });
    model
        .inject_lora(&targets, lora_r, lora_alpha)
        .map_err(to_py_err)?;

    let vars = model.trainable_vars();
    let mut opt = AdamW::new(vars, lr, 0.9, 0.999, 1e-8, weight_decay).map_err(to_py_err)?;
    let mut scaler = GradScaler::default();
    let warmup_steps = ((total_steps as f64 * warmup_ratio).round() as usize).max(1);
    let mut sched = AdaptiveScheduler::new(lr, min_lr, warmup_steps);

    let out = Path::new(out_dir);
    std::fs::create_dir_all(out).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    // Auto-resume from the latest valid `checkpoint-<step>/adapter.safetensors` in `out_dir`.
    let mut start_step: usize = 0;
    let mut last_ckpt: Option<std::path::PathBuf> = None;
    if let Ok(entries) = std::fs::read_dir(out) {
        let mut best: Option<(usize, std::path::PathBuf)> = None;
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if let Some(rest) = name.strip_prefix("checkpoint-") {
                if let Ok(step_num) = rest.parse::<usize>() {
                    if path.join("adapter.safetensors").exists()
                        && best.as_ref().map(|(s, _)| step_num > *s).unwrap_or(true)
                    {
                        best = Some((step_num, path));
                    }
                }
            }
        }
        if let Some((step_num, ckpt_path)) = best {
            let adapter_file = ckpt_path.join("adapter.safetensors");
            let loaded = model
                .load_lora_safetensors(&adapter_file)
                .map_err(to_py_err)?;
            if loaded > 0 && step_num < total_steps {
                start_step = step_num;
                last_ckpt = Some(ckpt_path.clone());
                println!(
                    "[Auto-Resume] Loaded {loaded} LoRA layers from {} -> resuming at step {}/{total_steps}",
                    adapter_file.display(),
                    start_step + 1
                );
            }
        }
    }

    let tele_path = out.join("telemetry.jsonl");
    let mut tele_file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&tele_path)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    let t0 = Instant::now();
    let mut total_tokens: usize = 0;

    let mut val_loss_best = f64::INFINITY;
    let mut bad_evals: usize = 0;
    let val_count = if shard.num_sequences >= 40 {
        (shard.num_sequences / 20).min(20)
    } else {
        0
    };
    let train_count = shard.num_sequences.saturating_sub(val_count);
    let eff_accum = plan.grad_accum.max(1);
    let trainable_refs = model.trainable_vars();

    println!(
        "[AutoPlan] gpus={} | devices={:?} | dtype={} | seq_len={} | grad_accum={} | train_seqs={} | val_seqs={} | steps={} (start={}) | save_every={}",
        plan.world_size, plan.devices, plan.dtype, seq_len, eff_accum, train_count, val_count, total_steps, start_step + 1, save_every
    );

    for step in start_step..total_steps {
        let step_t0 = Instant::now();
        let cur_lr = sched.lr_for_step(step);
        let mut acc_grads: Vec<Option<candle_core::Tensor>> = vec![None; trainable_refs.len()];
        let mut loss_sum = 0.0f32;
        let inv_accum = 1.0 / (eff_accum as f64);

        for micro in 0..eff_accum {
            let seq_idx = (step * eff_accum + micro) % train_count.max(1);
            let (x_ids, y_ids) = shard.get_sequence(seq_idx);
            let x = Tensor::from_u32(x_ids, &[1, seq_len], device).map_err(to_py_err)?;
            let y = Tensor::from_u32(y_ids, &[seq_len], device).map_err(to_py_err)?;

            let logits = model.forward(&x).map_err(to_py_err)?;
            let loss = Tensor::chunked_cross_entropy(&logits, &y, 256).map_err(to_py_err)?;
            let micro_loss = loss.item_f32().map_err(to_py_err)?;
            if !micro_loss.is_finite() {
                eprintln!(
                    "[STOP] Non-finite loss ({micro_loss}) detected at step {}/{} (micro {})! Stopping immediately to protect weights.",
                    step + 1,
                    total_steps,
                    micro + 1
                );
                return Err(PyRuntimeError::new_err(format!(
                    "training stopped: non-finite loss ({micro_loss}) at step {}",
                    step + 1
                )));
            }
            loss_sum += micro_loss;

            let scaled = loss
                .inner
                .affine(scaler.scale * inv_accum, 0.0)
                .map_err(|e| to_py_err(e.into()))?;
            let grads = scaled.backward().map_err(|e| to_py_err(e.into()))?;
            for (i, var) in trainable_refs.iter().enumerate() {
                if let Some(g) = grads.get(var) {
                    acc_grads[i] = Some(match acc_grads[i].take() {
                        Some(prev) => prev.add(g).map_err(|e| to_py_err(e.into()))?,
                        None => g.clone(),
                    });
                }
            }
        }

        let loss_val = loss_sum / (eff_accum as f32);
        let (next_lr, ema_loss, lr_action) = sched.observe(step, loss_val as f64);
        let ema_ppl = ema_loss.min(20.0).exp();
        if lr_action == "plateau_decay" || lr_action == "spike_damp" {
            println!(
                "[AdaptiveLR] step={} action={} | ema_loss={:.4} (ema_ppl={:.2}) | lr: {:.2e} -> {:.2e}",
                step + 1,
                lr_action,
                ema_loss,
                ema_ppl,
                cur_lr,
                next_lr
            );
        }

        opt.set_lr(cur_lr);
        let grad_inf = opt
            .step_accum(&acc_grads, scaler.inv_scale(), 1.0)
            .map_err(to_py_err)?;
        scaler.update(grad_inf);
        if grad_inf {
            eprintln!(
                "[SKIP] Non-finite gradient detected at step {}/{} — skipped optimizer update & lowered GradScaler.",
                step + 1,
                total_steps
            );
            continue;
        }

        let step_tokens = seq_len * eff_accum;
        total_tokens += step_tokens;
        let step_dt = step_t0.elapsed().as_secs_f64().max(1e-6);
        let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
        let tok_s = step_tokens as f64 / step_dt;
        let avg_tok_s = total_tokens as f64 / elapsed;
        let eta_s = (total_steps - (step + 1)) as f64 * (elapsed / (step + 1) as f64);
        let ppl = if loss_val.is_finite() {
            loss_val.min(20.0).exp()
        } else {
            f32::INFINITY
        };

        let mut val_loss_opt: Option<f64> = None;
        if val_count > 0
            && save_every > 0
            && ((step + 1) % save_every == 0 || (step + 1) == total_steps)
        {
            let mut vsum = 0.0f64;
            for vi in 0..val_count {
                let (vx_ids, vy_ids) = shard.get_sequence(train_count + vi);
                let vx = Tensor::from_u32(vx_ids, &[1, seq_len], device).map_err(to_py_err)?;
                let vy = Tensor::from_u32(vy_ids, &[seq_len], device).map_err(to_py_err)?;
                let vlogits = model.forward(&vx).map_err(to_py_err)?;
                let vloss = Tensor::chunked_cross_entropy(&vlogits, &vy, 256).map_err(to_py_err)?;
                vsum += vloss.item_f32().map_err(to_py_err)? as f64;
            }
            let vavg = vsum / (val_count as f64);
            val_loss_opt = Some(vavg);
            let vppl = vavg.min(20.0).exp();
            if vavg < val_loss_best {
                val_loss_best = vavg;
                bad_evals = 0;
                let best_dir = out.join("best");
                std::fs::create_dir_all(&best_dir)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                model
                    .save_lora_safetensors(&best_dir.join("adapter.safetensors"))
                    .map_err(to_py_err)?;
                println!(
                    "[VAL] step={} val_loss={:.4} (val_ppl={:.2}) — NEW BEST saved!",
                    step + 1,
                    vavg,
                    vppl
                );
            } else {
                bad_evals += 1;
                println!(
                    "[VAL] step={} val_loss={:.4} (best {:.4}) — bad_evals={bad_evals}/5",
                    step + 1,
                    vavg,
                    val_loss_best
                );
            }
        }

        let rec = serde_json::json!({
            "step": step + 1,
            "total_steps": total_steps,
            "loss": loss_val,
            "ema_loss": ema_loss,
            "val_loss": val_loss_opt,
            "ppl": if ppl.is_finite() { serde_json::json!(ppl) } else { serde_json::Value::Null },
            "ema_ppl": ema_ppl,
            "lr": cur_lr,
            "lr_action": lr_action,
            "grad_accum": eff_accum,
            "gpus": plan.world_size,
            "dtype": plan.dtype,
            "tokens": total_tokens,
            "tok_s": tok_s,
            "avg_tok_s": avg_tok_s,
            "step_ms": step_dt * 1000.0,
            "elapsed_s": elapsed,
            "eta_s": eta_s,
            "model_type": model.config().model_type,
        });
        writeln!(tele_file, "{rec}").map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        if (step + 1) % log_every.max(1) == 0 || step == 0 || (step + 1) == total_steps {
            println!(
                "step {}/{} | gpus={} | accum={} | loss={:.4} (ema {:.4}) | ppl={:.2} (ema {:.2}) | lr={:.2e} | tok/s={:.1} (avg {:.1}) | ms={:.1} | eta={:.0}s",
                step + 1, total_steps, plan.world_size, eff_accum, loss_val, ema_loss, ppl, ema_ppl, cur_lr, tok_s, avg_tok_s, step_dt * 1000.0, eta_s
            );
        }

        if bad_evals >= 5 {
            println!("[EarlyStop] Stopping at step {} — best val_loss={:.4} saved in {}/best/adapter.safetensors", step + 1, val_loss_best, out.display());
            break;
        }

        if save_every > 0 && ((step + 1) % save_every == 0 || (step + 1) == total_steps) {
            let ckpt_dir = out.join(format!("checkpoint-{}", step + 1));
            std::fs::create_dir_all(&ckpt_dir)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            model
                .save_lora_safetensors(&ckpt_dir.join("adapter.safetensors"))
                .map_err(to_py_err)?;
            if let Some(prev) = last_ckpt.take() {
                if prev != ckpt_dir && prev.exists() {
                    let _ = std::fs::remove_dir_all(&prev);
                    println!("[DELETED] {}", prev.display());
                }
            }
            println!("[SAVED] {} (LoRA adapter only)", ckpt_dir.display());
            last_ckpt = Some(ckpt_dir);
        }
    }

    Ok(tele_path.to_string_lossy().to_string())
}

#[pyfunction]
#[pyo3(signature = (response, expected=None))]
fn score_response_json(response: &str, expected: Option<&str>) -> PyResult<String> {
    let engine = rt_core::rl::RewardEngine::new(rt_core::rl::RewardConfig::default());
    let breakdown = engine.score(response, expected);
    serde_json::to_string(&breakdown).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (rewards, eps=1e-6))]
fn grpo_advantages(rewards: Vec<f32>, eps: f32) -> Vec<f32> {
    rt_core::rl::compute_advantages(&rewards, eps)
}

#[pymodule]
fn _backend(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDevice>()?;
    m.add_class::<PyTensor>()?;
    m.add_class::<PyModel>()?;
    m.add_class::<PyCosineScheduler>()?;
    m.add_function(wrap_pyfunction!(supported_model_types, m)?)?;
    m.add_function(wrap_pyfunction!(detect_gpus_json, m)?)?;
    m.add_function(wrap_pyfunction!(auto_plan_json, m)?)?;
    m.add_function(wrap_pyfunction!(train_rust, m)?)?;
    m.add_function(wrap_pyfunction!(score_response_json, m)?)?;
    m.add_function(wrap_pyfunction!(grpo_advantages, m)?)?;
    Ok(())
}
