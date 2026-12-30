//! `llm_core`: Core Transformer specification, binary shard reader, stacking planner,
//! and resumable training state for Phases 0-4 of `docs/PLAN.md`.
//!
//! Designed to stay `std`-only so it compiles cleanly everywhere and integrates directly
//! with a `candle` CUDA FP16 backend when enabled on GPU nodes (Kaggle 2x Tesla T4).

pub mod model;
pub mod vision;
#[cfg(feature = "brain_stack")]
pub mod brain_stack;
pub mod qwen;
pub mod replay;
pub mod train;

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

/// Model architecture specification (matches `docs/MODEL_SPEC_10M.md`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelSpec {
    pub name: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub max_seq_len: usize,
    pub tie_word_embeddings: bool,
}

impl ModelSpec {
    /// Phase 0 baseline: ~10M parameter decoder-only Transformer.
    pub fn spec_10m() -> Self {
        Self {
            name: "ttb-10m".to_string(),
            vocab_size: 8192,
            hidden_size: 256,
            num_layers: 6,
            num_heads: 8,
            intermediate_size: 1024,
            max_seq_len: 512,
            tie_word_embeddings: true,
        }
    }

    /// Approximate total parameter count.
    pub fn estimated_params(&self) -> usize {
        let embed = self.vocab_size * self.hidden_size;
        let attn = 4 * self.hidden_size * self.hidden_size;
        let mlp = 3 * self.hidden_size * self.intermediate_size;
        let norms = 2 * self.hidden_size;
        let per_layer = attn + mlp + norms;
        let head = if self.tie_word_embeddings { 0 } else { embed };
        embed + self.num_layers * per_layer + self.hidden_size + head
    }

    /// Standard tensor names expected by the registry (`crates/registry`).
    pub fn expected_tensor_names(&self) -> Vec<String> {
        let mut names = vec!["model.embed_tokens.weight".to_string()];
        for i in 0..self.num_layers {
            names.push(format!("model.layers.{i}.input_layernorm.weight"));
            names.push(format!("model.layers.{i}.self_attn.q_proj.weight"));
            names.push(format!("model.layers.{i}.self_attn.k_proj.weight"));
            names.push(format!("model.layers.{i}.self_attn.v_proj.weight"));
            names.push(format!("model.layers.{i}.self_attn.o_proj.weight"));
            names.push(format!("model.layers.{i}.post_attention_layernorm.weight"));
            names.push(format!("model.layers.{i}.mlp.gate_proj.weight"));
            names.push(format!("model.layers.{i}.mlp.up_proj.weight"));
            names.push(format!("model.layers.{i}.mlp.down_proj.weight"));
        }
        names.push("model.norm.weight".to_string());
        names
    }
}

/// Phase 1: Reader for little-endian `u32` token shards emitted by `mymodel prepare`.
pub fn read_u32_shard(path: &Path) -> io::Result<Vec<u32>> {
    let mut f = File::open(path)?;
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes)?;
    if bytes.len() % 4 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "shard byte length is not a multiple of 4",
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// Validates decoded token ids before any training step touches them.
///
/// * `len >= min_len` guarantees at least one full batch window fits in the shard.
/// * every id must be `< vocab_size`. Raw UTF-8, ASCII, or UTF-16LE text misread as
///   `u32_le` produces ids in the millions, so this check rejects wrong-format shards
///   before they reach the model (where they would crash or silently corrupt the loss).
pub fn validate_tokens(tokens: &[u32], vocab_size: usize, min_len: usize) -> Result<(), String> {
    if tokens.len() < min_len {
        return Err(format!("shard too short: {} tokens < required {min_len}", tokens.len()));
    }
    for (i, &t) in tokens.iter().enumerate() {
        if t as usize >= vocab_size {
            return Err(format!(
                "token id {t} at index {i} >= vocab_size {vocab_size}: shard is not u32_le token ids \
                 (raw text, UTF-16 or wrong dtype?)"
            ));
        }
    }
    Ok(())
}

/// `read_u32_shard` followed by `validate_tokens`. Use this on every training/eval path.
pub fn read_u32_shard_checked(path: &Path, vocab_size: usize, min_len: usize) -> io::Result<Vec<u32>> {
    let tokens = read_u32_shard(path)?;
    validate_tokens(&tokens, vocab_size, min_len)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{}: {e}", path.display())))?;
    Ok(tokens)
}

/// Anchor (L2) penalty toward frozen reference weights, used against forgetting:
/// `lambda * sum((w - w_anchor)^2)`. Returns an error on length mismatch instead of panicking.
pub fn anchor_l2(current: &[f32], anchor: &[f32], lambda: f64) -> Result<f64, String> {
    if current.len() != anchor.len() {
        return Err(format!("anchor length mismatch: {} != {}", current.len(), anchor.len()));
    }
    let s: f64 = current
        .iter()
        .zip(anchor)
        .map(|(c, a)| {
            let d = (*c as f64) - (*a as f64);
            d * d
        })
        .sum();
    Ok(lambda * s)
}

/// Phase 2: Cosine learning rate schedule with linear warmup (used with AdamW + FP16 loss scaling).
pub fn cosine_lr(step: usize, total_steps: usize, warmup_steps: usize, peak_lr: f64, min_lr: f64) -> f64 {
    if total_steps == 0 {
        return min_lr;
    }
    if step < warmup_steps && warmup_steps > 0 {
        return peak_lr * ((step + 1) as f64 / warmup_steps as f64);
    }
    let progress = ((step.saturating_sub(warmup_steps)) as f64
        / (total_steps.saturating_sub(warmup_steps).max(1)) as f64)
        .clamp(0.0, 1.0);
    min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + (std::f64::consts::PI * progress).cos())
}

/// Phase 2: Resumable training cursor for Kaggle 12-hour session boundaries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResumeState {
    pub step: usize,
    pub data_offset: usize,
    pub seed: u64,
    pub num_layers: usize,
}

impl ResumeState {
    /// Minimal `std`-only JSON serializer (no extra crate dependency).
    pub fn to_json(&self) -> String {
        format!(
            "{{\"step\":{},\"data_offset\":{},\"seed\":{},\"num_layers\":{}}}\n",
            self.step, self.data_offset, self.seed, self.num_layers
        )
    }

    /// Minimal `std`-only JSON parser matching `to_json()`.
    pub fn from_json(raw: &str) -> Option<Self> {
        let parse_u64 = |key: &str| -> Option<u64> {
            let needle = format!("\"{key}\":");
            let start = raw.find(&needle)? + needle.len();
            let rest = raw[start..].trim_start();
            let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
            rest[..end].parse::<u64>().ok()
        };
        Some(Self {
            step: parse_u64("step")? as usize,
            data_offset: parse_u64("data_offset")? as usize,
            seed: parse_u64("seed")?,
            num_layers: parse_u64("num_layers")? as usize,
        })
    }
}

/// Phase 3: Identity-safe layer stacking plan (zero-init residual outputs + differential LR).
#[derive(Clone, Debug)]
pub struct StackExpansionPlan {
    pub from_layers: usize,
    pub to_layers: usize,
    pub zero_init_tensors: Vec<String>,
    pub old_layer_lr_scale: f64,
    pub new_layer_lr_scale: f64,
    pub replay_ratio: f64,
    pub anchor_lambda: f64,
}

impl StackExpansionPlan {
    pub fn expand_depth(current: &ModelSpec, add_layers: usize) -> Self {
        let mut zero_init_tensors = Vec::new();
        for i in current.num_layers..(current.num_layers + add_layers) {
            zero_init_tensors.push(format!("model.layers.{i}.self_attn.o_proj.weight"));
            zero_init_tensors.push(format!("model.layers.{i}.mlp.down_proj.weight"));
        }
        Self {
            from_layers: current.num_layers,
            to_layers: current.num_layers + add_layers,
            zero_init_tensors,
            old_layer_lr_scale: 0.25,
            new_layer_lr_scale: 1.0,
            replay_ratio: 0.10,
            anchor_lambda: 0.05,
        }
    }
}

impl StackExpansionPlan {
    /// Zeroes every residual-output tensor of the newly added layers so each new block
    /// computes `x + 0 + 0 = x` at the moment it is inserted (identity-safe stacking).
    /// Returns the number of tensors zeroed. Missing tensors are an error, never skipped.
    pub fn zero_init_identity(
        &self,
        tensors: &mut std::collections::BTreeMap<String, Vec<f32>>,
    ) -> Result<usize, String> {
        let mut n = 0usize;
        for name in &self.zero_init_tensors {
            match tensors.get_mut(name) {
                Some(v) => {
                    for x in v.iter_mut() {
                        *x = 0.0;
                    }
                    n += 1;
                }
                None => return Err(format!("zero-init tensor missing: {name}")),
            }
        }
        Ok(n)
    }

    /// True when every planned zero-init tensor is present and exactly zero.
    pub fn is_identity_safe(&self, tensors: &std::collections::BTreeMap<String, Vec<f32>>) -> bool {
        self.zero_init_tensors.iter().all(|name| {
            tensors
                .get(name)
                .map_or(false, |v| v.iter().all(|x| *x == 0.0))
        })
    }
}

/// Phase 3: Acceptance gate check matching `docs/PLAN.md` (`rollback_tol`).
pub fn gate_accepts(parent_forget_loss: f64, new_forget_loss: f64, rollback_tol: f64) -> bool {
    if !parent_forget_loss.is_finite() || !new_forget_loss.is_finite() {
        return false;
    }
    let limit = parent_forget_loss * (1.0 + rollback_tol);
    new_forget_loss <= limit
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_10m_tensor_names_and_params() {
        let s = ModelSpec::spec_10m();
        let names = s.expected_tensor_names();
        assert_eq!(names.len(), 2 + s.num_layers * 9);
        assert!(s.estimated_params() > 8_000_000 && s.estimated_params() < 12_000_000);
    }

    #[test]
    fn cosine_and_stack_plan_and_gate() {
        let lr0 = cosine_lr(0, 100, 10, 1e-3, 1e-4);
        let lr_end = cosine_lr(100, 100, 10, 1e-3, 1e-4);
        assert!(lr0 < 1e-3 && (lr_end - 1e-4).abs() < 1e-9);

        let plan = StackExpansionPlan::expand_depth(&ModelSpec::spec_10m(), 2);
        assert_eq!(plan.from_layers, 6);
        assert_eq!(plan.to_layers, 8);
        assert_eq!(plan.zero_init_tensors.len(), 4);

        assert!(gate_accepts(2.0, 2.08, 0.05));
        assert!(!gate_accepts(2.0, 2.15, 0.05));
    }

    #[test]
    fn validate_tokens_rejects_text_and_short_shards() {
        // Valid byte-fallback ids (byte+2) for "ok".
        assert!(validate_tokens(&[113, 115, 1], 8192, 3).is_ok());
        // ASCII text "the quick" misread as u32 -> huge ids.
        let text_as_u32: Vec<u32> = vec![0x6568_7420, 0x7175_6963];
        assert!(validate_tokens(&text_as_u32, 8192, 1).is_err());
        assert!(validate_tokens(&[1, 2], 8192, 3).is_err());
    }

    #[test]
    fn identity_stack_zero_init_and_anchor() {
        let spec = ModelSpec::spec_10m();
        let plan = StackExpansionPlan::expand_depth(&spec, 1);
        let mut t = std::collections::BTreeMap::new();
        for n in &plan.zero_init_tensors {
            t.insert(n.clone(), vec![0.5f32; 4]);
        }
        assert!(!plan.is_identity_safe(&t));
        assert_eq!(plan.zero_init_identity(&mut t).unwrap(), 2);
        assert!(plan.is_identity_safe(&t));
        assert!(plan.zero_init_identity(&mut std::collections::BTreeMap::new()).is_err());

        assert_eq!(anchor_l2(&[1.0, 2.0], &[1.0, 2.0], 0.5).unwrap(), 0.0);
        assert!((anchor_l2(&[2.0], &[0.0], 0.5).unwrap() - 2.0).abs() < 1e-12);
        assert!(anchor_l2(&[1.0], &[1.0, 2.0], 0.5).is_err());
    }
}
