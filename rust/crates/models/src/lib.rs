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
    fn inject_lora(&mut self, targets: &[String], r: usize, alpha: f64, dropout: f64) -> Result<usize>;
    fn merge_lora(&mut self) -> Result<()>;
    fn expand_layers(&mut self, add_layers: usize) -> Result<usize>;
    fn merge_and_grow(&mut self, add_layers: usize) -> Result<usize>;
    fn trainable_vars(&self) -> Vec<Var>;
    fn named_tensors(&self) -> std::collections::HashMap<String, candle_core::Tensor>;
    fn named_lora_tensors(&self) -> std::collections::HashMap<String, candle_core::Tensor> {
        std::collections::HashMap::new()
    }
    /// Forward with gradient checkpointing. Returns logits and the detached
    /// input of each layer. Default: no checkpointing (just calls `forward`).
    fn forward_checkpointed(
        &self,
        input_ids: &Tensor,
    ) -> Result<(Tensor, Vec<candle_core::Tensor>)> {
        let logits = self.forward(input_ids)?;
        Ok((logits, Vec::new()))
    }
    /// Manual backward pass for gradient checkpointing.
    /// `detached_inputs[i]` is the detached input to layer `i`.
    /// `dloss_dlogits` is dLoss/dLogits.
    /// Returns gradients for each entry in `trainable_vars()` (same order).
    fn backward_checkpointed(
        &self,
        _detached_inputs: &[candle_core::Tensor],
        _dloss_dlogits: &candle_core::Tensor,
    ) -> Result<Vec<Option<candle_core::Tensor>>> {
        Err(rt_core::RtError::Candle(candle_core::Error::Msg(
            "backward_checkpointed not implemented for this model".into(),
        )))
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
