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

/// Single source of truth for supported and explicitly unsupported architectures.
pub struct ModelSpec {
    pub model_type: &'static str,
    pub family: &'static str,
    pub supported: bool,
    pub verified: bool,
    pub note: &'static str,
}

pub const MODEL_SPECS: &[ModelSpec] = &[
    ModelSpec { model_type: "llama", family: "llama", supported: true, verified: true, note: "GQA + RoPE + RMSNorm" },
    ModelSpec { model_type: "mistral", family: "mistral", supported: true, verified: true, note: "GQA + RoPE + RMSNorm + sliding_window" },
    ModelSpec { model_type: "qwen2", family: "qwen2", supported: true, verified: true, note: "GQA + RoPE + RMSNorm + QKV bias" },
    ModelSpec { model_type: "qwen3", family: "qwen2", supported: true, verified: false, note: "Llama-compatible GQA + RoPE + RMSNorm (not yet verified)" },
    ModelSpec { model_type: "smollm2", family: "llama", supported: true, verified: false, note: "Llama-compatible GQA + RoPE + RMSNorm (not yet verified)" },
    ModelSpec { model_type: "yi", family: "llama", supported: true, verified: false, note: "Llama-compatible GQA + RoPE + RMSNorm (not yet verified)" },
    ModelSpec { model_type: "internlm2", family: "llama", supported: false, verified: false, note: "fused wqkv weights require conversion before support" },
    ModelSpec { model_type: "gemma", family: "gemma", supported: false, verified: false, note: "requires RMSNorm+1 and softcapping" },
    ModelSpec { model_type: "gemma2", family: "gemma", supported: false, verified: false, note: "requires RMSNorm+1 and softcapping" },
    ModelSpec { model_type: "phi3", family: "phi3", supported: false, verified: false, note: "requires fused qkv_proj unpacking" },
    ModelSpec { model_type: "deepseek_v2", family: "mla", supported: false, verified: false, note: "MLA architecture not supported yet" },
    ModelSpec { model_type: "mixtral", family: "moe", supported: false, verified: false, note: "MoE architecture not supported yet" },
    ModelSpec { model_type: "mamba", family: "mamba", supported: false, verified: false, note: "Mamba SSM architecture not yet supported" },
];

/// Central registry that instantiates models from `config.json` (`model_type`).
pub struct ModelRegistry;

impl ModelRegistry {
    pub fn supported_types() -> &'static [&'static str] {
        &["llama", "mistral", "qwen2", "qwen3", "smollm2", "yi"]
    }

    pub fn lookup(model_type: &str) -> Option<&'static ModelSpec> {
        let lower = model_type.to_ascii_lowercase();
        MODEL_SPECS.iter().find(|s| s.model_type == lower)
    }

    pub fn is_supported(model_type: &str) -> bool {
        Self::lookup(model_type).map(|s| s.supported).unwrap_or(false)
    }

    /// Loads a supported causal LM from `config.json`.
    /// Rejects unsupported architectures with an explicit error.
    pub fn load(model_dir: &Path, dtype: DType, device: Device) -> Result<Box<dyn CausalLM>> {
        let cfg = ModelConfig::from_dir(model_dir)?;
        match Self::lookup(&cfg.model_type) {
            Some(spec) if spec.supported => {
                let vb = load_var_builder(model_dir, dtype, device)?;
                let model = GenericCausalLM::load(cfg, vb, dtype, device)?;
                Ok(Box::new(model))
            }
            Some(spec) => Err(rt_core::RtError::InvalidArg(format!(
                "Unsupported model_type '{}': {}. Supported: {:?}",
                cfg.model_type,
                spec.note,
                Self::supported_types()
            ))),
            None => Err(rt_core::RtError::InvalidArg(format!(
                "Unknown/unsupported model_type '{}'. Supported: {:?}",
                cfg.model_type,
                Self::supported_types()
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_rejects_unsupported_and_unknown_types() {
        for ty in ["internlm2", "gemma", "gemma2", "phi3", "deepseek_v2", "mixtral", "mamba", "unknown_arch"] {
            assert!(
                !ModelRegistry::is_supported(ty),
                "expected '{ty}' to be rejected as unsupported"
            );
        }
    }

    #[test]
    fn registry_verified_flags_match_tested_families() {
        for ty in ["llama", "mistral", "qwen2"] {
            let spec = ModelRegistry::lookup(ty).expect("missing spec");
            assert!(spec.supported && spec.verified, "expected '{ty}' supported & verified");
        }
        for ty in ["qwen3", "smollm2", "yi"] {
            let spec = ModelRegistry::lookup(ty).expect("missing spec");
            assert!(spec.supported && !spec.verified, "expected '{ty}' supported & unverified");
        }
    }
}
