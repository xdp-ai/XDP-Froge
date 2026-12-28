//! `models`: Architecture-agnostic `CausalLM` trait and `ModelRegistry`.

pub mod config;
pub mod transformer;

pub use config::ModelConfig;
pub use transformer::{GenericCausalLM, KvCache};

use candle_core::Var;
use rt_core::io::load_var_builder;
use rt_core::{DType, Device, Result, Tensor};
use std::path::Path;

/// Unified trait implemented by every causal language model architecture.
pub trait CausalLM: Send {
    fn config(&self) -> &ModelConfig;
    fn device(&self) -> Device;
    fn forward(&self, input_ids: &Tensor) -> Result<Tensor>;
    fn forward_base(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.forward(input_ids)
    }
    fn new_kv_cache(&self) -> KvCache;
    fn forward_cached(
        &self,
        input_ids: &Tensor,
        cache: &mut KvCache,
        start_pos: usize,
    ) -> Result<Tensor>;
    fn inject_lora(&mut self, targets: &[String], r: usize, alpha: f64) -> Result<usize>;
    fn merge_lora(&mut self) -> Result<()>;
    fn trainable_vars(&self) -> Vec<Var>;
    fn named_tensors(&self) -> std::collections::HashMap<String, candle_core::Tensor>;
    fn named_lora_tensors(&self) -> std::collections::HashMap<String, candle_core::Tensor> {
        std::collections::HashMap::new()
    }
    fn save_safetensors(&self, path: &Path) -> Result<()> {
        let tensors = self.named_tensors();
        rt_core::io::save_safetensors(&tensors, path)
    }
    fn save_lora_safetensors(&self, path: &Path) -> Result<()> {
        let tensors = self.named_lora_tensors();
        rt_core::io::save_safetensors(&tensors, path)
    }
    fn load_lora_safetensors(&mut self, _path: &Path) -> Result<usize> {
        Ok(0)
    }
}

/// Central registry that instantiates models from `config.json` (`model_type`).
pub struct ModelRegistry;

impl ModelRegistry {
    pub fn supported_types() -> &'static [&'static str] {
        &["auto"]
    }

    /// Automatically loads any open-source Transformer causal LM from `config.json`
    /// without restricting to a hardcoded list of `model_type` names.
    pub fn load(model_dir: &Path, dtype: DType, device: Device) -> Result<Box<dyn CausalLM>> {
        let cfg = ModelConfig::from_dir(model_dir)?;
        let vb = load_var_builder(model_dir, dtype, device)?;
        let model = GenericCausalLM::load(cfg, vb, dtype, device)?;
        Ok(Box::new(model))
    }
}
