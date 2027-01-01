//! `py_backend`: PyO3 bindings exposing `rt_core` and `models` as `mymodel._C`.

mod ddp;

use models::{CausalLM, ModelRegistry};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use rt_core::optim::{AdamW, AdaptiveScheduler, CosineScheduler, GradScaler};
use rt_core::{DType, Device, RtError, Tensor};
use candle_core::Var;
use std::path::Path;
use xdp_logging::{error, println, warn};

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

fn sample_token(logits: &candle_core::Tensor, temperature: f64, top_p: f64, rng: &mut u64) -> PyResult<u32> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(PyRuntimeError::new_err("temperature must be finite and > 0"));
    }
    if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) || top_p == 0.0 {
        return Err(PyRuntimeError::new_err("top_p must be in (0, 1]"));
    }
    let cpu_logits = logits
        .to_dtype(candle_core::DType::F32)
        .and_then(|tensor| tensor.to_device(&candle_core::Device::Cpu))
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    let values = cpu_logits
        .to_vec1::<f32>()
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
        return Err(PyRuntimeError::new_err("sampling logits are empty or non-finite"));
    }
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut probabilities: Vec<(usize, f64)> = values
        .iter()
        .enumerate()
        .map(|(id, value)| (id, ((*value as f64 - max) / temperature).exp()))
        .collect();
    let denominator = probabilities.iter().map(|(_, p)| p).sum::<f64>();
    if !denominator.is_finite() || denominator <= 0.0 {
        return Err(PyRuntimeError::new_err("sampling probability normalization failed"));
    }
    for (_, probability) in &mut probabilities {
        *probability /= denominator;
    }
    probabilities.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut kept = Vec::new();
    let mut cumulative = 0.0;
    for (id, probability) in probabilities {
        kept.push((id, probability));
        cumulative += probability;
        if cumulative >= top_p {
            break;
        }
    }
    let total = kept.iter().map(|(_, probability)| probability).sum::<f64>();
    let fallback = kept.first().map(|(id, _)| *id).unwrap_or(0);
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    let mut draw = (*rng as f64 / u64::MAX as f64) * total;
    for (id, probability) in kept {
        if draw < probability {
            return Ok(id as u32);
        }
        draw -= probability;
    }
    Ok(fallback as u32)
}

fn generate(
    model: &dyn CausalLM,
    prompt_ids: Vec<u32>,
    max_new_tokens: usize,
    eos_token_id: Option<u32>,
    sampling: Option<(f64, f64, u64)>,
) -> PyResult<Vec<u32>> {
    if prompt_ids.is_empty() {
        return Err(PyRuntimeError::new_err("prompt_ids cannot be empty"));
    }
    if let Some((temperature, top_p, _)) = sampling {
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(PyRuntimeError::new_err("temperature must be finite and > 0"));
        }
        if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) || top_p == 0.0 {
            return Err(PyRuntimeError::new_err("top_p must be in (0, 1]"));
        }
    }
    let mut tokens = prompt_ids;
    let max_ctx = model.config().max_position_embeddings;
    let context = tokens[tokens.len().saturating_sub(max_ctx)..].to_vec();
    let mut cache = model.new_kv_cache();
    let x = Tensor::from_u32(context.clone(), &[1, context.len()], model.device())
        .map_err(to_py_err)?;
    let mut logits = model
        .forward_cached(&x, &mut cache, 0)
        .map_err(to_py_err)?;
    let mut rng = sampling.map(|(_, _, seed)| {
        if seed == 0 {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos() as u64)
                .unwrap_or(0x9e3779b97f4a7c15)
                | 1
        } else {
            seed
        }
    });
    for _ in 0..max_new_tokens {
        let (_batch, seq_len, vocab) = logits.inner.dims3().map_err(|error| to_py_err(error.into()))?;
        let last_logits = logits
            .inner
            .narrow(1, seq_len - 1, 1)
            .and_then(|tensor| tensor.reshape((vocab,)))
            .and_then(|tensor| tensor.to_dtype(candle_core::DType::F32))
            .map_err(|error| to_py_err(error.into()))?;
        let next_id = match sampling {
            Some((temperature, top_p, _)) => {
                sample_token(
                    &last_logits,
                    temperature,
                    top_p,
                    rng.as_mut().expect("sampling initializes an RNG state"),
                )?
            }
            None => last_logits
                .argmax(0)
                .and_then(|tensor| tensor.to_scalar::<u32>())
                .map_err(|error| to_py_err(error.into()))?,
        };
        tokens.push(next_id);
        if Some(next_id) == eos_token_id {
            break;
        }
        let input = if cache.seq_len >= max_ctx {
            // Context is full: slide the window and rebuild the cache.
            cache = model.new_kv_cache();
            let window = tokens[tokens.len() - max_ctx..].to_vec();
            Tensor::from_u32(window, &[1, max_ctx], model.device()).map_err(to_py_err)?
        } else {
            Tensor::from_u32(vec![next_id], &[1, 1], model.device()).map_err(to_py_err)?
        };
        let start_pos = cache.seq_len;
        logits = model
            .forward_cached(&input, &mut cache, start_pos)
            .map_err(to_py_err)?;
    }
    Ok(tokens)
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
        generate(
            self.inner.as_ref(),
            prompt_ids,
            max_new_tokens,
            eos_token_id,
            None,
        )
    }

    #[pyo3(signature = (prompt_ids, max_new_tokens=64, eos_token_id=None, temperature=1.0, top_p=0.9, seed=0))]
    fn generate_ids_sampled(
        &self,
        prompt_ids: Vec<u32>,
        max_new_tokens: usize,
        eos_token_id: Option<u32>,
        temperature: f64,
        top_p: f64,
        seed: u64,
    ) -> PyResult<Vec<u32>> {
        generate(
            self.inner.as_ref(),
            prompt_ids,
            max_new_tokens,
            eos_token_id,
            Some((temperature, top_p, seed)),
        )
    }

    #[pyo3(signature = (targets, r=8, alpha=16.0, dropout=0.0))]
    fn inject_lora(&mut self, targets: Vec<String>, r: usize, alpha: f64, dropout: f64) -> PyResult<usize> {
        self.inner
            .inject_lora(&targets, r, alpha, dropout)
            .map_err(to_py_err)
    }

    fn merge_lora(&mut self) -> PyResult<()> {
        self.inner.merge_lora().map_err(to_py_err)
    }

    #[pyo3(signature = (add_layers=1))]
    fn expand_layers(&mut self, add_layers: usize) -> PyResult<usize> {
        self.inner.expand_layers(add_layers).map_err(to_py_err)
    }

    #[pyo3(signature = (add_layers=1))]
    fn merge_and_grow(&mut self, add_layers: usize) -> PyResult<usize> {
        self.inner.merge_and_grow(add_layers).map_err(to_py_err)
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

    fn grpo_step(
        &mut self,
        prompts: Vec<Vec<u32>>,
        completions: Vec<Vec<u32>>,
        advantages: Vec<f32>,
        lr: f64,
        kl_beta: f64,
    ) -> PyResult<f32> {
        if prompts.is_empty()
            || prompts.len() != completions.len()
            || prompts.len() != advantages.len()
        {
            return Err(PyRuntimeError::new_err(
                "GRPO prompts, completions, and advantages must have equal non-zero lengths",
            ));
        }
        if !lr.is_finite() || lr <= 0.0 || !kl_beta.is_finite() || kl_beta < 0.0 {
            return Err(PyRuntimeError::new_err(
                "GRPO learning rate must be positive and kl_beta non-negative",
            ));
        }

        let total_token_count: usize = completions.iter().map(Vec::len).sum();
        if total_token_count == 0 {
            return Err(PyRuntimeError::new_err("GRPO completions cannot be empty"));
        }
        let variables = self.inner.trainable_vars();
        if variables.is_empty() {
            return Err(PyRuntimeError::new_err("GRPO requires injected LoRA parameters"));
        }
        let mut accumulated_gradients: Vec<Option<candle_core::Tensor>> =
            vec![None; variables.len()];
        let mut loss_value = 0.0f32;
        for ((prompt, completion), advantage) in
            prompts.iter().zip(&completions).zip(&advantages)
        {
            if prompt.is_empty() || completion.is_empty() || !advantage.is_finite() {
                return Err(PyRuntimeError::new_err(
                    "GRPO examples require non-empty prompt/completion and finite advantage",
                ));
            }
            let mut ids = prompt.clone();
            ids.extend_from_slice(completion);
            let input =
                Tensor::from_u32(ids, &[1, prompt.len() + completion.len()], self.inner.device())
                    .map_err(to_py_err)?;
            let current_logits = self.inner.forward(&input).map_err(to_py_err)?;
            let reference_logits = self.inner.forward_base(&input).map_err(to_py_err)?;
            let (_, sequence_len, vocab) = current_logits
                .inner
                .dims3()
                .map_err(|error| to_py_err(error.into()))?;
            let (_, reference_len, reference_vocab) = reference_logits
                .inner
                .dims3()
                .map_err(|error| to_py_err(error.into()))?;
            if sequence_len != reference_len || vocab != reference_vocab {
                return Err(PyRuntimeError::new_err(
                    "GRPO reference and policy logits have incompatible shapes",
                ));
            }

            let mut current_terms = Vec::with_capacity(completion.len());
            let mut reference_terms = Vec::with_capacity(completion.len());
            for (offset, token) in completion.iter().enumerate() {
                let position = prompt.len() - 1 + offset;
                let target = Tensor::from_u32(vec![*token], &[1], self.inner.device())
                    .map_err(to_py_err)?;
                let current = current_logits
                    .inner
                    .narrow(1, position, 1)
                    .and_then(|tensor| tensor.reshape((1, vocab)))
                    .map_err(|error| to_py_err(error.into()))?;
                let reference = reference_logits
                    .inner
                    .narrow(1, position, 1)
                    .and_then(|tensor| tensor.reshape((1, vocab)))
                    .map_err(|error| to_py_err(error.into()))?;
                let current_loss = Tensor::cross_entropy(
                    &Tensor::from_candle(current),
                    &target,
                )
                .map_err(to_py_err)?;
                let reference_loss = Tensor::cross_entropy(
                    &Tensor::from_candle(reference),
                    &target,
                )
                .map_err(to_py_err)?;
                current_terms.push(
                    current_loss
                        .inner
                        .neg()
                        .and_then(|tensor| tensor.reshape((1,)))
                        .map_err(|error| to_py_err(error.into()))?,
                );
                reference_terms.push(
                    reference_loss
                        .inner
                        .neg()
                        .and_then(|tensor| tensor.reshape((1,)))
                        .map_err(|error| to_py_err(error.into()))?,
                );
            }
            let current_refs: Vec<&candle_core::Tensor> = current_terms.iter().collect();
            let reference_refs: Vec<&candle_core::Tensor> = reference_terms.iter().collect();
            let current_log_probs = candle_core::Tensor::cat(&current_refs, 0)
                .map_err(|error| to_py_err(error.into()))?;
            let reference_log_probs = candle_core::Tensor::cat(&reference_refs, 0)
                .map_err(|error| to_py_err(error.into()))?;
            let advantage_tensor = candle_core::Tensor::from_vec(
                vec![*advantage; completion.len()],
                current_log_probs.dims(),
                current_log_probs.device(),
            )
            .map_err(|error| to_py_err(error.into()))?;
            let loss = rt_core::rl::grpo_surrogate_loss(
                &current_log_probs,
                &reference_log_probs,
                &advantage_tensor,
                kl_beta,
            )
            .map_err(to_py_err)?;
            let weight = completion.len() as f64 / total_token_count as f64;
            let example_loss = loss
                .to_dtype(candle_core::DType::F32)
                .and_then(|value| value.to_scalar::<f32>())
                .map_err(|error| to_py_err(error.into()))?;
            if !example_loss.is_finite() {
                return Err(PyRuntimeError::new_err("GRPO loss is non-finite"));
            }
            loss_value += example_loss * weight as f32;
            let scaled = loss
                .affine(self.scaler.scale * weight, 0.0)
                .map_err(|error| to_py_err(error.into()))?;
            let gradients = scaled.backward().map_err(|error| to_py_err(error.into()))?;
            for (index, variable) in variables.iter().enumerate() {
                if let Some(gradient) = gradients.get(variable) {
                    accumulated_gradients[index] =
                        Some(match accumulated_gradients[index].take() {
                            Some(previous) => previous
                                .add(gradient)
                                .map_err(|error| to_py_err(error.into()))?,
                            None => gradient.clone(),
                        });
                }
            }
        }
        if !loss_value.is_finite() {
            return Err(PyRuntimeError::new_err("GRPO loss is non-finite"));
        }
        let optimizer = self
            .opt
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("initialize AdamW before GRPO updates"))?;
        optimizer.set_lr(lr);
        let found_inf = optimizer
            .step_accum(&accumulated_gradients, self.scaler.inv_scale(), 1.0)
            .map_err(to_py_err)?;
        self.scaler.update(found_inf);
        if found_inf {
            return Err(PyRuntimeError::new_err(
                "GRPO optimizer step skipped due to non-finite gradients",
            ));
        }
        Ok(loss_value)
    }

    fn save_optimizer_state(&self, path: &str) -> PyResult<()> {
        self.opt
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("AdamW is not initialized"))?
            .save_state(Path::new(path))
            .map_err(to_py_err)
    }

    fn load_optimizer_state(&mut self, path: &str) -> PyResult<()> {
        self.opt
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("AdamW is not initialized"))?
            .load_state(Path::new(path))
            .map_err(to_py_err)
    }

    fn save_scaler_state(&self, path: &str) -> PyResult<()> {
        let bytes = serde_json::to_vec(&self.scaler)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        std::fs::write(path, bytes)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    fn load_scaler_state(&mut self, path: &str) -> PyResult<()> {
        let bytes = std::fs::read(path)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        self.scaler = serde_json::from_slice(&bytes)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(())
    }

    fn scaler_state_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.scaler)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    fn load_scaler_state_json(&mut self, state: &str) -> PyResult<()> {
        self.scaler = serde_json::from_str(state)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(())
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

struct TrainerState<'a> {
    step: usize,
    total_steps: usize,
    warmup_steps: usize,
    grad_accum: usize,
    scheduler: &'a AdaptiveScheduler,
    scaler: &'a GradScaler,
    val_loss_best: f64,
    bad_evals: usize,
    total_tokens: usize,
    preserve_best_adapter: bool,
}

fn trainer_state_json(state: TrainerState<'_>) -> PyResult<serde_json::Value> {
    Ok(serde_json::json!({
        "schema_version": 1,
        "step": state.step,
        "total_steps": state.total_steps,
        "warmup_steps": state.warmup_steps,
        "grad_accum": state.grad_accum,
        "scheduler": serde_json::to_value(state.scheduler)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?,
        "scaler": serde_json::to_value(state.scaler)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?,
        "val_loss_best": state.val_loss_best,
        "bad_evals": state.bad_evals,
        "total_tokens": state.total_tokens,
        "preserve_best_adapter": state.preserve_best_adapter,
    }))
}

fn save_training_checkpoint(
    model: &dyn CausalLM,
    optimizer: &AdamW,
    out_dir: &Path,
    step: usize,
    state: &serde_json::Value,
) -> PyResult<std::path::PathBuf> {
    use std::io::Write;

    let checkpoint = out_dir.join(format!("checkpoint-{step}"));
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?
        .as_nanos();
    let staging = out_dir.join(format!(".checkpoint-{step}.tmp-{}-{nonce}", std::process::id()));
    let backup = out_dir.join(format!(".checkpoint-{step}.backup-{}", std::process::id()));
    std::fs::create_dir(&staging).map_err(|error| PyRuntimeError::new_err(error.to_string()))?;

    let save_result = (|| -> PyResult<()> {
        model
            .save_lora_safetensors(&staging.join("adapter.safetensors"))
            .map_err(to_py_err)?;
        optimizer
            .save_state(&staging.join("optimizer.safetensors"))
            .map_err(to_py_err)?;
        let state_path = staging.join("trainer_state.json");
        let mut state_file = std::fs::File::create(state_path)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        serde_json::to_writer_pretty(&mut state_file, state)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        state_file
            .write_all(b"\n")
            .and_then(|()| state_file.sync_all())
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(())
    })();
    if let Err(error) = save_result {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(error);
    }

    let had_checkpoint = checkpoint.exists();
    if backup.exists() {
        std::fs::remove_dir_all(&backup)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    }
    if had_checkpoint {
        std::fs::rename(&checkpoint, &backup)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    }
    if let Err(error) = std::fs::rename(&staging, &checkpoint) {
        if had_checkpoint {
            let _ = std::fs::rename(&backup, &checkpoint);
        }
        let _ = std::fs::remove_dir_all(&staging);
        return Err(PyRuntimeError::new_err(error.to_string()));
    }
    if had_checkpoint {
        std::fs::remove_dir_all(&backup)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    }
    Ok(checkpoint)
}

fn save_best_adapter(model: &dyn CausalLM, out_dir: &Path) -> PyResult<()> {
    let best_dir = out_dir.join("best");
    std::fs::create_dir_all(&best_dir)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?
        .as_nanos();
    let staging = best_dir.join(format!(".adapter-{}-{nonce}.tmp", std::process::id()));
    let best = best_dir.join("adapter.safetensors");
    model
        .save_lora_safetensors(&staging)
        .map_err(to_py_err)?;
    if let Err(error) = std::fs::rename(&staging, &best) {
        let _ = std::fs::remove_file(&staging);
        return Err(PyRuntimeError::new_err(error.to_string()));
    }
    Ok(())
}

fn evaluate_validation_loss(
    model: &dyn CausalLM,
    train_shard: &rt_core::PackedShard,
    separate_val_shard: Option<&rt_core::PackedShard>,
    train_count: usize,
    val_count: usize,
    seq_len: usize,
    device: Device,
) -> PyResult<f64> {
    let mut loss_sum = 0.0f64;
    for index in 0..val_count {
        let (input_ids, targets) = match separate_val_shard {
            Some(val_shard) => val_shard.get_sequence(index),
            None => train_shard.get_sequence(train_count + index),
        };
        let input = Tensor::from_u32(input_ids, &[1, seq_len], device).map_err(to_py_err)?;
        let targets = Tensor::from_u32(targets, &[seq_len], device).map_err(to_py_err)?;
        let logits = model.forward(&input).map_err(to_py_err)?;
        let loss = Tensor::chunked_cross_entropy(&logits, &targets, 256, 0.0).map_err(to_py_err)?;
        loss_sum += loss.item_f32().map_err(to_py_err)? as f64;
    }
    Ok(loss_sum / val_count as f64)
}

fn validate_checkpoint(
    path: &Path,
    step: usize,
    optimizer: &AdamW,
) -> std::result::Result<(), String> {
    let adapter_path = path.join("adapter.safetensors");
    let adapter = candle_core::safetensors::load(&adapter_path, &candle_core::Device::Cpu)
        .map_err(|error| format!("invalid adapter: {error}"))?;
    if !adapter.keys().any(|name| name.ends_with(".lora_a"))
        || !adapter.keys().any(|name| name.ends_with(".lora_b"))
    {
        return Err("adapter does not contain LoRA weights".to_string());
    }
    let state_path = path.join("trainer_state.json");
    if state_path.exists() {
        let optimizer_path = path.join("optimizer.safetensors");
        optimizer
            .validate_state(&optimizer_path)
            .map_err(|error| format!("invalid optimizer state: {error}"))?;
        let state: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&state_path).map_err(|error| error.to_string())?,
        )
        .map_err(|error| format!("invalid trainer state: {error}"))?;
        if state["schema_version"].as_u64() != Some(1)
            || state["step"].as_u64() != Some(step as u64)
            || state["scheduler"].is_null()
            || state["scaler"].is_null()
        {
            return Err("trainer state schema or step does not match checkpoint".to_string());
        }
    }
    Ok(())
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
    lora_dropout=0.0,
    lora_targets=None,
    save_every=50,
    log_every=1,
    target_tokens_per_step=4096,
    grad_accum=1,
    val_data_path=None,
    gradient_checkpointing=false,
    flash_attention=false,
    gradient_clip=None,
    label_smoothing=0.0,
    swa=false,
    fp8=false,
    world_size=1,
    kv_cache_quant=false,
    qlora=false,
    curriculum=false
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
    lora_dropout: f64,
    lora_targets: Option<Vec<String>>,
    save_every: usize,
    log_every: usize,
    target_tokens_per_step: usize,
    grad_accum: usize,
    val_data_path: Option<String>,
    gradient_checkpointing: bool,
    flash_attention: bool,
    gradient_clip: Option<f64>,
    label_smoothing: f64,
    swa: bool,
    fp8: bool,
    world_size: usize,
    kv_cache_quant: bool,
    qlora: bool,
    curriculum: bool,
) -> PyResult<String> {
    use std::io::Write;
    use std::time::Instant;

    let plan = rt_core::AutoPlan::compute(seq_len, target_tokens_per_step);
    let dtype = DType::parse(&plan.dtype).map_err(to_py_err)?;
    let device = plan.primary_device();

    // These options are accepted by the API but have no implementation yet.
    for (requested, name) in [
        (flash_attention, "flash_attention"),
        (fp8, "fp8"),
        (kv_cache_quant, "kv_cache_quant"),
        (qlora, "qlora"),
        (curriculum, "curriculum"),
    ] {
        if requested {
            warn!("{name} is not implemented yet and will be ignored");
        }
    }
    let mut ddp_devices: Vec<Device> = if world_size > 1 {
        let detected: Vec<Device> = plan
            .devices
            .iter()
            .filter_map(|d| Device::parse(d).ok())
            .collect();
        let target = world_size.min(detected.len()).max(1);
        if target < world_size {
            warn!(
                "requested world_size={world_size}, but only {target} device(s) detected; using world_size={target}"
            );
        }
        detected.into_iter().take(target).collect()
    } else {
        vec![device]
    };
    if ddp_devices.is_empty() {
        ddp_devices.push(device);
    }
    let effective_world = ddp_devices.len();
    let ddp_enabled = effective_world > 1;
    let ddp_sync_path = Path::new(out_dir).join(format!(".ddp-sync-{}.safetensors", std::process::id()));
    if !(0.0..1.0).contains(&lora_dropout) {
        return Err(PyRuntimeError::new_err("lora_dropout must be in [0, 1)"));
    }
    // The recomputed pass would draw a different mask and give wrong gradients.
    if gradient_checkpointing && lora_dropout > 0.0 {
        return Err(PyRuntimeError::new_err(
            "lora_dropout cannot be combined with gradient_checkpointing yet",
        ));
    }

    let mut shard =
        rt_core::PackedShard::from_bin(Path::new(data_path), seq_len).map_err(to_py_err)?;
    let (unique_seqs, removed_dups) = shard.dedup_sequences();
    if removed_dups > 0 {
        println!("[Dedup] kept={unique_seqs} unique sequences, removed={removed_dups} duplicates");
    }
    let separate_val_shard = if let Some(path) = val_data_path {
        let mut val_shard =
            rt_core::PackedShard::from_bin(Path::new(&path), seq_len).map_err(to_py_err)?;
        let (unique, removed) = val_shard.dedup_sequences();
        if removed > 0 {
            println!("[Dedup] validation kept={unique} unique sequences, removed={removed} duplicates");
        }
        Some(val_shard)
    } else {
        None
    };
    let val_count = if let Some(val_shard) = separate_val_shard.as_ref() {
        val_shard.num_sequences
    } else {
        validation_split_count(shard.num_sequences)
    };
    let train_count = if separate_val_shard.is_some() {
        shard.num_sequences
    } else {
        shard.num_sequences.saturating_sub(val_count)
    };
    let early_stopping_enabled = val_count >= 10;
    // Auto steps = one pass over the training sequences: each step consumes `grad_accum` of them.
    let total_steps = match steps {
        Some(s) if s > 0 => s,
        _ => train_count.div_ceil(grad_accum.max(1)).max(1),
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
        .inject_lora(&targets, lora_r, lora_alpha, lora_dropout)
        .map_err(to_py_err)?;

    let vars = model.trainable_vars();
    let mut opt = AdamW::new(vars, lr, 0.9, 0.999, 1e-8, weight_decay).map_err(to_py_err)?;
    let mut scaler = GradScaler::default();
    let mut warmup_steps = ((total_steps as f64 * warmup_ratio).round() as usize).max(1);
    let mut sched = AdaptiveScheduler::new(lr, min_lr, warmup_steps);
    let mut eff_accum = grad_accum.max(1);
    let mut val_loss_best = f64::INFINITY;
    let mut bad_evals: usize = 0;
    let mut total_tokens: usize = 0;
    let mut preserve_best_adapter = false;

    let out = Path::new(out_dir);
    std::fs::create_dir_all(out).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    // Auto-resume from the latest valid `checkpoint-<step>/adapter.safetensors` in `out_dir`.
    let mut start_step: usize = 0;
    let mut recent_ckpts: Vec<std::path::PathBuf> = Vec::new();
    let mut candidates = Vec::new();
    for entry in std::fs::read_dir(out).map_err(|error| PyRuntimeError::new_err(error.to_string()))? {
        let entry = entry.map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if let Some(rest) = name.strip_prefix("checkpoint-") {
                if let Ok(step_num) = rest.parse::<usize>() {
                    candidates.push((step_num, path));
                }
            }
    }
    candidates.sort_by_key(|candidate| std::cmp::Reverse(candidate.0));
    let mut latest_valid = None;
    for (step_num, path) in candidates {
        match validate_checkpoint(&path, step_num, &opt) {
            Ok(()) => {
                latest_valid = Some((step_num, path));
                break;
            }
            Err(reason) => warn!(
                "ignoring unhealthy checkpoint {}: {reason}",
                path.display()
            ),
        }
    }
    if let Some((step_num, ckpt_path)) = latest_valid {
            let adapter_file = ckpt_path.join("adapter.safetensors");
            let loaded = model
                .load_lora_safetensors(&adapter_file)
                .map_err(to_py_err)?;
            if loaded > 0 {
                start_step = step_num.min(total_steps);
                recent_ckpts.push(ckpt_path.clone());
                if step_num < total_steps {
                    let state_path = ckpt_path.join("trainer_state.json");
                    let optimizer_path = ckpt_path.join("optimizer.safetensors");
                    if state_path.is_file() && optimizer_path.is_file() {
                    let state: serde_json::Value = serde_json::from_slice(
                        &std::fs::read(&state_path)
                            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?,
                    )
                    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                    if state["schema_version"].as_u64() != Some(1)
                        || state["step"].as_u64() != Some(step_num as u64)
                    {
                        return Err(PyRuntimeError::new_err(format!(
                            "invalid trainer state in checkpoint {}",
                            ckpt_path.display()
                        )));
                    }
                    opt.load_state(&optimizer_path).map_err(to_py_err)?;
                    sched = serde_json::from_value(state["scheduler"].clone())
                        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                    scaler = serde_json::from_value(state["scaler"].clone())
                        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                    warmup_steps = state["warmup_steps"]
                        .as_u64()
                        .unwrap_or(warmup_steps as u64) as usize;
                    eff_accum = state["grad_accum"]
                        .as_u64()
                        .unwrap_or(eff_accum as u64) as usize;
                    val_loss_best = state["val_loss_best"].as_f64().unwrap_or(f64::INFINITY);
                    bad_evals = state["bad_evals"].as_u64().unwrap_or(0) as usize;
                    total_tokens = state["total_tokens"].as_u64().unwrap_or(0) as usize;
                    preserve_best_adapter =
                        state["preserve_best_adapter"].as_bool().unwrap_or(false);
                    if state["total_steps"].as_u64() != Some(total_steps as u64) {
                        warn!(
                            "requested steps ({total_steps}) differ from checkpoint total_steps ({})",
                            state["total_steps"].as_u64().unwrap_or(0)
                        );
                    }
                    println!(
                        "[Auto-Resume] restored complete training state from {} -> resuming at step {}/{total_steps}",
                        ckpt_path.display(),
                        start_step + 1
                    );
                    } else {
                        preserve_best_adapter = out.join("best/adapter.safetensors").is_file();
                        if preserve_best_adapter && val_count > 0 {
                            let best_adapter = out.join("best/adapter.safetensors");
                            let recovery_adapter =
                                out.join(format!(".resume-adapter-{}.safetensors", std::process::id()));
                            model
                                .save_lora_safetensors(&recovery_adapter)
                                .map_err(|e| to_py_err(e))?;
                            let best_loss = model
                                .load_lora_safetensors(&best_adapter)
                                .map_err(to_py_err)
                                .and_then(|_| {
                                    evaluate_validation_loss(
                                        model.as_ref(),
                                        &shard,
                                        separate_val_shard.as_ref(),
                                        train_count,
                                        val_count,
                                        seq_len,
                                        device,
                                    )
                                });
                            let restore = model.load_lora_safetensors(&recovery_adapter);
                            let _ = std::fs::remove_file(&recovery_adapter);
                            restore.map_err(to_py_err)?;
                            match best_loss {
                                Ok(loss) if loss.is_finite() => {
                                    val_loss_best = loss;
                                    preserve_best_adapter = false;
                                }
                                Ok(_) => {
                                    warn!("legacy best adapter has a non-finite validation loss; preserving it");
                                }
                                Err(error) => return Err(error),
                            }
                        }
                        warn!(
                            "checkpoint {} predates full-state checkpoints; optimizer, scheduler, scaler, and validation history restart",
                            ckpt_path.display()
                        );
                        println!(
                            "[Auto-Resume] loaded {loaded} LoRA layers from {} -> resuming at step {}/{total_steps}",
                            adapter_file.display(),
                            start_step + 1
                        );
                    }
                } else {
                    println!(
                        "[Auto-Resume] checkpoint {} already reached configured steps ({total_steps})",
                        ckpt_path.display()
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
    if val_count == 0 {
        warn!(
            "only {} unique training sequences and no separate validation shard; validation and early stopping are disabled",
            shard.num_sequences
        );
    } else if !early_stopping_enabled {
        warn!(
            "validation has only {val_count} sequences; early stopping is disabled"
        );
    }
    let trainable_refs = model.trainable_vars();

    let mut ddp_replicas: Vec<Box<dyn CausalLM>> = Vec::new();
    let mut ddp_replica_vars: Vec<Vec<Var>> = Vec::new();
    if ddp_enabled {
        for &rep_dev in &ddp_devices[1..] {
            let mut replica =
                ModelRegistry::load(Path::new(model_dir), dtype, rep_dev).map_err(to_py_err)?;
            replica
                .inject_lora(&targets, lora_r, lora_alpha, lora_dropout)
                .map_err(to_py_err)?;
            ddp_replica_vars.push(replica.trainable_vars());
            ddp_replicas.push(replica);
        }
        ddp::broadcast_lora_weights(model.as_ref(), &mut ddp_replicas, &ddp_sync_path)
            .map_err(to_py_err)?;
    }

    if gradient_checkpointing && plan.min_free_vram_mb >= 40_000 {
        println!(
            "[AutoPerf] GPU has {} MB free VRAM — disabling `gradient_checkpointing` can speed up training by ~1.3x–1.4x.",
            plan.min_free_vram_mb
        );
    }
    if plan.dtype == "bf16" {
        println!("[AutoPerf] native bf16 enabled (SM >= 8.0) — minimal GradScaler overhead.");
    }

    let micro_bs: usize = if gradient_checkpointing {
        plan.micro_batch_size.min(eff_accum).max(1)
    } else {
        1
    };
    let num_micros = eff_accum.div_ceil(micro_bs).max(1);

    println!(
        "[AutoPlan] gpus={} | ddp={} | devices={:?} | dtype={} | seq_len={} | micro_bs={} | grad_accum={} | train_seqs={} | val_seqs={} | steps={} (start={}) | save_every={}",
        effective_world,
        if ddp_enabled { "on" } else { "off" },
        ddp_devices,
        plan.dtype,
        seq_len,
        micro_bs,
        eff_accum,
        train_count,
        val_count,
        total_steps,
        start_step + 1,
        save_every
    );

    for step in start_step..total_steps {
        let step_t0 = Instant::now();
        let cur_lr = sched.lr_for_step(step);
        let mut acc_grads: Vec<Option<candle_core::Tensor>> = vec![None; trainable_refs.len()];
        let mut loss_sum = 0.0f32;
        let inv_accum = 1.0 / (num_micros as f64);

        for micro in 0..num_micros {
            let start_m = micro * micro_bs;
            let this_bs = micro_bs.min(eff_accum - start_m);
            let mut idxs = Vec::with_capacity(this_bs);
            for k in 0..this_bs {
                let seq_idx = if ddp_enabled {
                    ddp::shard_seq_idx(step, eff_accum, start_m + k, 0, effective_world, train_count)
                } else {
                    (step * eff_accum + start_m + k) % train_count.max(1)
                };
                idxs.push(seq_idx);
            }
            let (x_ids, y_ids) = shard.get_batch(&idxs);
            let x = Tensor::from_u32(x_ids, &[this_bs, seq_len], device).map_err(to_py_err)?;
            let y = Tensor::from_u32(y_ids, &[this_bs * seq_len], device).map_err(to_py_err)?;

            if gradient_checkpointing {
                let (logits, detached_inputs) =
                    model.forward_checkpointed(&x).map_err(to_py_err)?;

                // Compute loss AND dLoss/dLogits in a single pass via a detached Var
                // so we never run chunked_cross_entropy twice over the full vocab.
                let logits_var =
                    Var::from_tensor(&logits.inner).map_err(|e| to_py_err(e.into()))?;
                let logits_rt =
                    Tensor::from_candle(candle_core::Tensor::clone(&*logits_var));
                let loss = Tensor::chunked_cross_entropy(&logits_rt, &y, 512, label_smoothing)
                    .map_err(to_py_err)?;
                let micro_loss = loss.item_f32().map_err(to_py_err)?;
                if !micro_loss.is_finite() {
                    error!(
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

                let gs = loss.inner.backward().map_err(|e| to_py_err(e.into()))?;
                let dloss_dlogits = gs
                    .get(&*logits_var)
                    .ok_or_else(|| {
                        PyRuntimeError::new_err("missing logits gradient in GradStore")
                    })?
                    .clone();

                // Same loss scaling as the non-checkpointed path.
                let dloss_dlogits = dloss_dlogits
                    .affine(scaler.scale * inv_accum, 0.0)
                    .map_err(|e| to_py_err(e.into()))?;

                // Manual backward through layers in reverse.
                let param_grads = model
                    .backward_checkpointed(&detached_inputs, &dloss_dlogits)
                    .map_err(to_py_err)?;
                for (i, g) in param_grads.into_iter().enumerate() {
                    if let Some(grad) = g {
                        acc_grads[i] = Some(match acc_grads[i].take() {
                            Some(prev) => prev
                                .broadcast_add(&grad)
                                .map_err(|e| to_py_err(e.into()))?,
                            None => grad,
                        });
                    }
                }
            } else {
                let _training = rt_core::nn::lora::TrainingMode::new();
                let logits = model.forward(&x).map_err(to_py_err)?;
                let loss = Tensor::chunked_cross_entropy(&logits, &y, 256, label_smoothing)
                    .map_err(to_py_err)?;
                let micro_loss = loss.item_f32().map_err(to_py_err)?;
                if !micro_loss.is_finite() {
                    error!(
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
        }

        if ddp_enabled {
            let mut replica_grads: Vec<Vec<Option<candle_core::Tensor>>> =
                Vec::with_capacity(effective_world);
            replica_grads.push(acc_grads);
            let mut replica_loss_sum = 0.0f32;
            let mut replica_micros = 0usize;

            for (r_idx, (replica, rep_vars)) in ddp_replicas
                .iter()
                .zip(ddp_replica_vars.iter())
                .enumerate()
            {
                let rank = r_idx + 1;
                let rep_dev = ddp_devices[rank];
                let mut r_acc: Vec<Option<candle_core::Tensor>> = vec![None; rep_vars.len()];

                for micro in 0..eff_accum {
                    let seq_idx = ddp::shard_seq_idx(
                        step,
                        eff_accum,
                        micro,
                        rank,
                        effective_world,
                        train_count,
                    );
                    let (x_ids, y_ids) = shard.get_sequence(seq_idx);
                    let x = Tensor::from_u32(x_ids, &[1, seq_len], rep_dev).map_err(to_py_err)?;
                    let y = Tensor::from_u32(y_ids, &[seq_len], rep_dev).map_err(to_py_err)?;

                    let _training = rt_core::nn::lora::TrainingMode::new();
                    let logits = replica.forward(&x).map_err(to_py_err)?;
                    let loss = Tensor::chunked_cross_entropy(&logits, &y, 256, label_smoothing)
                        .map_err(to_py_err)?;
                    let micro_loss = loss.item_f32().map_err(to_py_err)?;
                    if !micro_loss.is_finite() {
                        error!(
                            "[STOP] Non-finite loss ({micro_loss}) detected on rank {rank} at step {}/{} (micro {})!",
                            step + 1,
                            total_steps,
                            micro + 1
                        );
                        return Err(PyRuntimeError::new_err(format!(
                            "training stopped: non-finite loss ({micro_loss}) on rank {rank} at step {}",
                            step + 1
                        )));
                    }
                    replica_loss_sum += micro_loss;
                    replica_micros += 1;

                    let scaled = loss
                        .inner
                        .affine(scaler.scale * inv_accum, 0.0)
                        .map_err(|e| to_py_err(e.into()))?;
                    let grads = scaled.backward().map_err(|e| to_py_err(e.into()))?;
                    for (i, var) in rep_vars.iter().enumerate() {
                        if let Some(g) = grads.get(var) {
                            r_acc[i] = Some(match r_acc[i].take() {
                                Some(prev) => prev.add(g).map_err(|e| to_py_err(e.into()))?,
                                None => g.clone(),
                            });
                        }
                    }
                }
                replica_grads.push(r_acc);
            }

            let primary_candle_dev = device.to_candle().map_err(to_py_err)?;
            acc_grads = ddp::all_reduce_mean(&replica_grads, &primary_candle_dev)
                .map_err(|e| to_py_err(e.into()))?;
            if replica_micros > 0 {
                loss_sum += replica_loss_sum;
            }
        }

        let total_micros = if ddp_enabled {
            num_micros * effective_world
        } else {
            num_micros
        };
        let loss_val = loss_sum / (total_micros as f32);
        let (next_lr, ema_loss, lr_action) = sched.observe(step, loss_val as f64);
        let ema_ppl = ema_loss.min(20.0).exp();

        // Gradient clipping by global norm (prevents exploding gradients).
        if let Some(max_norm) = gradient_clip {
            let mut sum_sq = 0.0f64;
            for g in acc_grads.iter().flatten() {
                let part = g
                    .to_dtype(candle_core::DType::F32)
                    .and_then(|g| g.sqr())
                    .and_then(|g| g.sum_all())
                    .and_then(|g| g.to_scalar::<f32>())
                    .map_err(|e| to_py_err(e.into()))?;
                sum_sq += f64::from(part);
            }
            // Gradients are still multiplied by the loss scale; unscale the norm.
            let total_norm = sum_sq.sqrt() * scaler.inv_scale();
            let max_norm = max_norm as f64;
            if total_norm > max_norm {
                let scale = max_norm / (total_norm + 1e-6);
                for g in acc_grads.iter_mut().flatten() {
                    *g = g.affine(scale, 0.0).map_err(|e| to_py_err(e.into()))?;
                }
            }
        }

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
        if !grad_inf && ddp_enabled {
            ddp::broadcast_lora_weights(model.as_ref(), &mut ddp_replicas, &ddp_sync_path)
                .map_err(to_py_err)?;
        }
        if grad_inf {
            warn!(
                "[SKIP] Non-finite gradient detected at step {}/{} — skipped optimizer update & lowered GradScaler.",
                step + 1,
                total_steps
            );
            if save_every > 0 && ((step + 1) % save_every == 0 || (step + 1) == total_steps) {
                let state = trainer_state_json(TrainerState {
                    step: step + 1,
                    total_steps,
                    warmup_steps,
                    grad_accum: eff_accum,
                    scheduler: &sched,
                    scaler: &scaler,
                    val_loss_best,
                    bad_evals,
                    total_tokens,
                    preserve_best_adapter,
                })?;
                let ckpt_dir =
                    save_training_checkpoint(model.as_ref(), &opt, out, step + 1, &state)?;
                // SWA averages the last 5 checkpoints, so keep them on disk.
                recent_ckpts.retain(|p| p != &ckpt_dir);
                recent_ckpts.push(ckpt_dir.clone());
                while recent_ckpts.len() > if swa { 5 } else { 1 } {
                    let previous = recent_ckpts.remove(0);
                    if previous != ckpt_dir && previous.exists() {
                        std::fs::remove_dir_all(&previous)
                            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                    }
                }
                println!("[SAVED] {}", ckpt_dir.display());
            }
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
            let vavg = evaluate_validation_loss(
                model.as_ref(),
                &shard,
                separate_val_shard.as_ref(),
                train_count,
                val_count,
                seq_len,
                device,
            )?;
            val_loss_opt = Some(vavg);
            let vppl = vavg.min(20.0).exp();
            if vavg < val_loss_best {
                val_loss_best = vavg;
                bad_evals = 0;
                if !preserve_best_adapter {
                    save_best_adapter(model.as_ref(), out)?;
                    println!(
                        "[VAL] step={} val_loss={:.4} (val_ppl={:.2}) — NEW BEST saved!",
                        step + 1,
                        vavg,
                        vppl
                    );
                } else {
                    println!(
                        "[VAL] step={} val_loss={:.4}; preserving unscored legacy best adapter",
                        step + 1,
                        vavg
                    );
                }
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
            "gpus": 1,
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
                step + 1, total_steps, 1, eff_accum, loss_val, ema_loss, ppl, ema_ppl, cur_lr, tok_s, avg_tok_s, step_dt * 1000.0, eta_s
            );
        }

        if save_every > 0 && ((step + 1) % save_every == 0 || (step + 1) == total_steps) {
            let state = trainer_state_json(TrainerState {
                step: step + 1,
                total_steps,
                warmup_steps,
                grad_accum: eff_accum,
                scheduler: &sched,
                scaler: &scaler,
                val_loss_best,
                bad_evals,
                total_tokens,
                preserve_best_adapter,
            })?;
            let ckpt_dir =
                save_training_checkpoint(model.as_ref(), &opt, out, step + 1, &state)?;
            // SWA averages the last 5 checkpoints, so keep them on disk.
            recent_ckpts.retain(|p| p != &ckpt_dir);
            recent_ckpts.push(ckpt_dir.clone());
            while recent_ckpts.len() > if swa { 5 } else { 1 } {
                let prev = recent_ckpts.remove(0);
                if prev != ckpt_dir && prev.exists() {
                    std::fs::remove_dir_all(&prev)
                        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                    println!("[DELETED] {}", prev.display());
                }
            }
            println!("[SAVED] {}", ckpt_dir.display());
        }

        if early_stopping_enabled && bad_evals >= 5 {
            println!("[EarlyStop] Stopping at step {} — best val_loss={:.4} saved in {}/best/adapter.safetensors", step + 1, val_loss_best, out.display());
            break;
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

fn validation_split_count(sequence_count: usize) -> usize {
    if sequence_count >= 40 {
        (sequence_count / 20).min(20)
    } else if sequence_count >= 10 {
        (sequence_count / 10).max(2).min(sequence_count - 1)
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::{sample_token, validation_split_count, PyModel};
    use models::{CausalLM, ModelConfig, ModelRegistry};
    use rt_core::optim::{AdamW, AdaptiveScheduler, GradScaler};
    use rt_core::{DType, Device};
    use std::collections::HashMap;

    #[test]
    fn validation_split_handles_thresholds() {
        assert_eq!(validation_split_count(9), 0);
        assert_eq!(validation_split_count(10), 2);
        assert_eq!(validation_split_count(39), 3);
        assert_eq!(validation_split_count(40), 2);
    }

    fn tiny_model() -> (Box<dyn CausalLM>, std::path::PathBuf) {
        let cfg = ModelConfig {
            model_type: "llama".to_string(),
            vocab_size: 8,
            hidden_size: 4,
            num_hidden_layers: 1,
            num_attention_heads: 1,
            num_key_value_heads: Some(1),
            intermediate_size: 8,
            max_position_embeddings: 8,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            tie_word_embeddings: true,
            attention_bias: false,
            use_swiglu: true,
            sliding_window: None,
            rope_scaling: None,
            kv_cache_quant: false,
            fp8_enabled: false,
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            hidden_act: None,
        };
        let device = candle_core::Device::Cpu;
        let mut tensors = HashMap::new();
        for (name, shape) in [
            ("model.embed_tokens.weight", vec![8, 4]),
            ("model.layers.0.input_layernorm.weight", vec![4]),
            ("model.layers.0.self_attn.q_proj.weight", vec![4, 4]),
            ("model.layers.0.self_attn.k_proj.weight", vec![4, 4]),
            ("model.layers.0.self_attn.v_proj.weight", vec![4, 4]),
            ("model.layers.0.self_attn.o_proj.weight", vec![4, 4]),
            ("model.layers.0.post_attention_layernorm.weight", vec![4]),
            ("model.layers.0.mlp.gate_proj.weight", vec![8, 4]),
            ("model.layers.0.mlp.up_proj.weight", vec![8, 4]),
            ("model.layers.0.mlp.down_proj.weight", vec![4, 8]),
            ("model.norm.weight", vec![4]),
        ] {
            tensors.insert(
                name.to_string(),
                candle_core::Tensor::ones(shape, candle_core::DType::F32, &device).unwrap(),
            );
        }
        let model_dir = std::env::temp_dir().join(format!(
            "py-backend-model-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::write(
            model_dir.join("config.json"),
            serde_json::to_vec(&cfg).unwrap(),
        )
        .unwrap();
        rt_core::io::save_safetensors(&tensors, &model_dir.join("model.safetensors")).unwrap();
        (
            ModelRegistry::load(&model_dir, DType::F32, Device::Cpu).unwrap(),
            model_dir,
        )
    }

    #[test]
    fn generation_continues_past_the_context_window() {
        let (model, model_dir) = tiny_model();
        let max_ctx = model.config().max_position_embeddings;
        let prompt = vec![1u32; max_ctx + 2];
        let out = super::generate(model.as_ref(), prompt.clone(), 5, None, None).unwrap();
        assert_eq!(out.len(), prompt.len() + 5);
        std::fs::remove_dir_all(model_dir).unwrap();
    }

    #[test]
    fn sampled_generation_respects_nucleus_threshold() {
        let logits = candle_core::Tensor::from_vec(
            vec![0.0f32, 2.0, 9.0, 1.0],
            4,
            &candle_core::Device::Cpu,
        )
        .unwrap();
        let mut rng = 123;
        assert_eq!(sample_token(&logits, 0.8, 0.1, &mut rng).unwrap(), 2);
    }

    #[test]
    fn grpo_update_trains_only_the_lora_parameters() {
        let (mut inner, model_dir) = tiny_model();
        inner
            .inject_lora(&["q_proj".to_string()], 2, 2.0, 0.0)
            .unwrap();
        let optimizer = AdamW::new(inner.trainable_vars(), 1e-3, 0.9, 0.999, 1e-8, 0.0)
            .unwrap();
        let mut model = PyModel {
            inner,
            opt: Some(optimizer),
            scaler: GradScaler::default(),
        };
        let loss = model
            .grpo_step(
                vec![vec![1, 2], vec![1, 2]],
                vec![vec![3], vec![4]],
                vec![1.0, -1.0],
                1e-3,
                0.02,
            )
            .unwrap();
        assert!(loss.is_finite());
        assert_eq!(model.opt.as_ref().unwrap().step_num, 1);
        drop(model);
        std::fs::remove_dir_all(model_dir).unwrap();
    }

    #[test]
    fn checkpoints_atomically_include_adapter_optimizer_and_trainer_state() {
        let (mut inner, model_dir) = tiny_model();
        inner
            .inject_lora(&["q_proj".to_string()], 2, 2.0, 0.0)
            .unwrap();
        let optimizer = AdamW::new(inner.trainable_vars(), 1e-3, 0.9, 0.999, 1e-8, 0.0)
            .unwrap();
        let output_dir = std::env::temp_dir().join(format!(
            "py-backend-checkpoint-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        std::fs::create_dir_all(&output_dir).unwrap();
        let mut scheduler = AdaptiveScheduler::new(1e-3, 1e-5, 1);
        scheduler.observe(0, 1.0);
        let scaler = GradScaler::default();
        let state = super::trainer_state_json(super::TrainerState {
            step: 1,
            total_steps: 2,
            warmup_steps: 1,
            grad_accum: 1,
            scheduler: &scheduler,
            scaler: &scaler,
            val_loss_best: f64::INFINITY,
            bad_evals: 0,
            total_tokens: 0,
            preserve_best_adapter: false,
        })
        .unwrap();
        let checkpoint =
            super::save_training_checkpoint(inner.as_ref(), &optimizer, &output_dir, 1, &state)
                .unwrap();
        assert!(checkpoint.join("adapter.safetensors").is_file());
        assert!(checkpoint.join("optimizer.safetensors").is_file());
        let saved_state: serde_json::Value =
            serde_json::from_slice(&std::fs::read(checkpoint.join("trainer_state.json")).unwrap())
                .unwrap();
        assert_eq!(saved_state["step"], 1);
        assert_eq!(saved_state["schema_version"], 1);

        let replacement = super::trainer_state_json(super::TrainerState {
            step: 1,
            total_steps: 2,
            warmup_steps: 1,
            grad_accum: 1,
            scheduler: &scheduler,
            scaler: &scaler,
            val_loss_best: f64::INFINITY,
            bad_evals: 1,
            total_tokens: 0,
            preserve_best_adapter: false,
        })
        .unwrap();
        super::save_training_checkpoint(
            inner.as_ref(),
            &optimizer,
            &output_dir,
            1,
            &replacement,
        )
        .unwrap();
        let replaced_state: serde_json::Value = serde_json::from_slice(
            &std::fs::read(checkpoint.join("trainer_state.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(replaced_state["bad_evals"], 1);
        assert_eq!(std::fs::read_dir(&output_dir).unwrap().count(), 1);
        drop(inner);
        std::fs::remove_dir_all(output_dir).unwrap();
        std::fs::remove_dir_all(model_dir).unwrap();
    }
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
