//! Dynamic `ModelConfig` parsed from Hugging Face `config.json`.

use rt_core::{Result, RtError};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelConfig {
    #[serde(default = "default_model_type")]
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    pub intermediate_size: usize,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub attention_bias: bool,
    /// Use SwiGLU instead of GELU in MLP (LLaMA-style, stronger capacity).
    #[serde(default = "default_true")]
    pub use_swiglu: bool,
    /// Sliding window attention size (None = full attention). Reduces VRAM for long contexts.
    #[serde(default)]
    pub sliding_window: Option<usize>,
    /// RoPE scaling method: "ntk", "linear", or an object like {"type": "linear", "factor": 8.0}.
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    /// Quantize KV cache to int8 to reduce inference VRAM.
    #[serde(default = "default_false")]
    pub kv_cache_quant: bool,
    /// Enable fp8 mixed precision (Hopper/Ada GPUs).
    #[serde(default = "default_false")]
    pub fp8_enabled: bool,
}

fn default_model_type() -> String {
    "llama".to_string()
}
fn default_max_pos() -> usize {
    2048
}
fn default_eps() -> f64 {
    1e-6
}
fn default_rope_theta() -> f64 {
    10_000.0
}
fn default_true() -> bool {
    true
}
fn default_false() -> bool {
    false
}

impl ModelConfig {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// Reads `<model_dir>/config.json` dynamically.
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("config.json");
        let raw = std::fs::read_to_string(&path).map_err(|e| {
            RtError::InvalidArg(format!("failed to read {}: {e}", path.display()))
        })?;
        let mut cfg: Self = serde_json::from_str(&raw)?;
        // Qwen2 uses QKV bias by default even if `attention_bias` is omitted.
        if cfg.model_type.eq_ignore_ascii_case("qwen2") {
            cfg.attention_bias = true;
        }
        Ok(cfg)
    }

    /// Phase 0 baseline ~10M parameter config.
    pub fn custom_10m() -> Self {
        Self {
            model_type: "custom_lm".to_string(),
            vocab_size: 8192,
            hidden_size: 256,
            num_hidden_layers: 6,
            num_attention_heads: 8,
            num_key_value_heads: Some(8),
            intermediate_size: 1024,
            max_position_embeddings: 512,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            tie_word_embeddings: true,
            attention_bias: false,
            use_swiglu: true,
            sliding_window: None,
            rope_scaling: None,
            kv_cache_quant: false,
            fp8_enabled: false,
        }
    }
}
