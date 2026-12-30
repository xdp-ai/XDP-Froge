//! Qwen2.5-0.5B (500M) pretrained base loader + LoRA adapter training core.
//!
//! Keeps default builds `std`-only and enables real GPU FP16 execution under
//! `--features cuda` (Tesla T4 SM 7.5: FP16 weights/activations + F32 loss + Dynamic Loss Scaling).

use std::path::PathBuf;

/// Qwen2.5-0.5B architectural configuration matching Hugging Face `config.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct QwenConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub intermediate_size: usize,
    pub max_seq_len: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub tie_word_embeddings: bool,
}

impl QwenConfig {
    /// Default Qwen/Qwen2.5-0.5B-Instruct specification (~494M params).
    pub fn qwen2_5_0_5b() -> Self {
        Self {
            vocab_size: 151_936,
            hidden_size: 896,
            num_layers: 24,
            num_heads: 14,
            num_kv_heads: 2,
            intermediate_size: 4_864,
            max_seq_len: 2_048,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            tie_word_embeddings: true,
        }
    }

    /// Reads model dimensions dynamically from `<model_dir>/config.json` (zero extra deps).
    pub fn from_model_dir(model_dir: &std::path::Path) -> Self {
        let mut c = Self::qwen2_5_0_5b();
        let Ok(raw) = std::fs::read_to_string(model_dir.join("config.json")) else {
            return c;
        };
        let get_val = |key: &str| -> Option<&str> {
            let needle = format!("\"{key}\"");
            let pos = raw.find(&needle)?;
            let rest = &raw[pos + needle.len()..];
            let colon = rest.find(':')?;
            let after = rest[colon + 1..].trim_start();
            let end = after.find(|ch: char| ch == ',' || ch == '}' || ch == '\n' || ch == '\r').unwrap_or(after.len());
            Some(after[..end].trim())
        };
        if let Some(x) = get_val("vocab_size").and_then(|s| s.parse::<usize>().ok()) { c.vocab_size = x; }
        if let Some(x) = get_val("hidden_size").and_then(|s| s.parse::<usize>().ok()) { c.hidden_size = x; }
        if let Some(x) = get_val("num_hidden_layers").and_then(|s| s.parse::<usize>().ok()) { c.num_layers = x; }
        if let Some(x) = get_val("num_attention_heads").and_then(|s| s.parse::<usize>().ok()) { c.num_heads = x; }
        if let Some(x) = get_val("num_key_value_heads").and_then(|s| s.parse::<usize>().ok()) { c.num_kv_heads = x; }
        if let Some(x) = get_val("intermediate_size").and_then(|s| s.parse::<usize>().ok()) { c.intermediate_size = x; }
        if let Some(x) = get_val("rms_norm_eps").and_then(|s| s.parse::<f64>().ok()) { c.rms_norm_eps = x; }
        if let Some(x) = get_val("rope_theta").and_then(|s| s.parse::<f64>().ok()) { c.rope_theta = x; }
        if let Some(x) = get_val("tie_word_embeddings").and_then(|s| s.parse::<bool>().ok()) { c.tie_word_embeddings = x; }
        c
    }

    /// Approximate total base parameter count.
    pub fn estimated_params(&self) -> usize {
        let head_dim = self.hidden_size / self.num_heads;
        let kv_dim = self.num_kv_heads * head_dim;
        let embed = self.vocab_size * self.hidden_size;
        let attn = self.hidden_size * self.hidden_size
            + 2 * self.hidden_size * kv_dim
            + self.hidden_size * self.hidden_size
            + self.hidden_size
            + 2 * kv_dim;
        let mlp = 3 * self.hidden_size * self.intermediate_size;
        let norms = 2 * self.hidden_size;
        embed + self.num_layers * (attn + mlp + norms) + self.hidden_size
    }

    /// Standard Hugging Face `model.safetensors` tensor names for Qwen2.5.
    pub fn expected_tensor_names(&self) -> Vec<String> {
        let mut names = vec!["model.embed_tokens.weight".to_string()];
        for i in 0..self.num_layers {
            names.push(format!("model.layers.{i}.input_layernorm.weight"));
            names.push(format!("model.layers.{i}.self_attn.q_proj.weight"));
            names.push(format!("model.layers.{i}.self_attn.q_proj.bias"));
            names.push(format!("model.layers.{i}.self_attn.k_proj.weight"));
            names.push(format!("model.layers.{i}.self_attn.k_proj.bias"));
            names.push(format!("model.layers.{i}.self_attn.v_proj.weight"));
            names.push(format!("model.layers.{i}.self_attn.v_proj.bias"));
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

/// CLI configuration for `ttb-train qwen-train`.
#[derive(Clone, Debug)]
pub struct QwenTrainConfig {
    pub model_dir: PathBuf,
    pub train_shard: PathBuf,
    pub val_shard: Option<PathBuf>,
    pub out_dir: PathBuf,
    pub steps: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub peak_lr: f64,
    pub min_lr: f64,
    pub warmup_steps: usize,
    pub weight_decay: f64,
    pub lora_r: usize,
    pub lora_alpha: f64,
    pub log_every: usize,
    pub save_every: usize,
    pub seed: u64,
    pub device: String,
    pub resume: bool,
    pub hf_repo: Option<String>,
    /// `f16` (default, Tesla T4) or `f32`. `bf16` is rejected: SM 7.5 has no native BF16.
    pub dtype: String,
    /// Global L2 gradient-norm clip after unscaling. `0` disables clipping.
    pub grad_clip: f64,
    /// Micro-batches per optimizer step (single-GPU path). Multi-GPU path ignores it (keep 1).
    pub grad_accum: usize,
    /// Batches averaged for each validation loss (deterministic, from the frozen val shard).
    pub val_batches: usize,
    /// Abort after this many consecutive skipped (non-finite) steps.
    pub max_skips: usize,
    pub init_loss_scale: f64,
    /// Stability floor for the dynamic loss scale.
    pub min_loss_scale: f64,
    /// Stop after this many consecutive validation checks without improvement. 0 disables.
    pub patience: usize,
    /// Insert a BrainFilterStack after every N-th layer. 0 disables. Requires `--features brain_stack`.
    pub brain_every: usize,
    /// Bottleneck width of each BrainFilterStack.
    pub brain_bottleneck: usize,
    /// LoRA adapter name. Files become lora_<adapter>.safetensors; "default" keeps legacy names.
    pub adapter: String,
    /// Modality of the training shard; its replay bank is keyed by this name.
    pub modality: String,
    /// Fraction of batch rows replaced with replay windows from other modalities. 0 disables.
    pub replay_ratio: f64,
    /// Replay directories written by earlier stages (their <modality>.bin files).
    pub replay_dirs: Vec<PathBuf>,
    /// Theoretical token cap for the whole plan, printed next to steps x batch x seq_len. None = not set.
    pub token_cap: Option<u64>,
}

impl Default for QwenTrainConfig {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::from("models/qwen2.5-0.5b"),
            train_shard: PathBuf::from("data/prepared/train_shard_000.bin"),
            val_shard: None,
            out_dir: PathBuf::from("runs/qwen_0_5b_lora"),
            steps: 200,
            batch_size: 2,
            seq_len: 256,
            // Conservative defaults for LoRA on a 0.5B base in FP16: lower peak LR than the
            // generic 2e-4, a longer warmup, and gradient clipping on by default.
            peak_lr: 1e-4,
            min_lr: 1e-5,
            warmup_steps: 50,
            weight_decay: 0.01,
            lora_r: 16,
            lora_alpha: 32.0,
            log_every: 10,
            save_every: 50,
            seed: 42,
            device: "cuda".to_string(),
            resume: false,
            hf_repo: None,
            dtype: "f16".to_string(),
            grad_clip: 1.0,
            val_batches: 8,
            max_skips: 50,
            init_loss_scale: 4096.0,
            min_loss_scale: 128.0,
            patience: 3,
            brain_every: 0,
            brain_bottleneck: 64,
            adapter: "default".to_string(),
            modality: "text".to_string(),
            replay_ratio: 0.0,
            replay_dirs: Vec::new(),
            token_cap: None,
            grad_accum: 1,
        }
    }
}

impl QwenTrainConfig {
    /// File name of this adapter's weights.
    pub fn lora_file_name(&self) -> String {
        format!("lora_{}.safetensors", self.adapter)
    }
    /// Variable-name prefix for this adapter. "default" stays unprefixed so legacy checkpoints load unchanged.
    pub fn lora_prefix(&self) -> Option<String> {
        if self.adapter == "default" { None } else { Some(self.adapter.clone()) }
    }
}

/// Minimum shard length, in full batch windows (`batch * (seq_len + 1)`), before training starts.
#[cfg(feature = "candle")]
const MIN_SHARD_FACTOR: usize = 4;

#[cfg(feature = "candle")]
mod inner {
    use super::{QwenConfig, QwenTrainConfig};
    use crate::model::{cross_entropy_loss_f32, RmsNorm, RotaryEmbedding, SwiGluMlp};
    use super::MIN_SHARD_FACTOR;
    use crate::train::{guard, LossScaler, ShardBatcher};
    use crate::{cosine_lr, read_u32_shard_checked, ResumeState};
    use candle_core::{DType, Device, Result, Tensor, Var};
    use candle_nn::{embedding, AdamW, Embedding, Init, Module, Optimizer, ParamsAdamW, VarBuilder, VarMap};
    use std::path::{Path, PathBuf};
    use std::fs::{self, OpenOptions};
    use std::io::Write;
    use std::time::Instant;

    /// Frozen base linear layer with trainable identity-safe LoRA adapter (`lora_b` = 0).
    pub struct LoraLinear {
        weight: Tensor,
        bias: Option<Tensor>,
        lora_a: Tensor,
        lora_b: Tensor,
        scale: f64,
    }

    impl LoraLinear {
        pub fn load(
            in_dim: usize,
            out_dim: usize,
            use_bias: bool,
            r: usize,
            alpha: f64,
            base_vb: VarBuilder,
            lora_vb: VarBuilder,
        ) -> Result<Self> {
            let weight = base_vb.get((out_dim, in_dim), "weight")?;
            let bias = if use_bias {
                Some(base_vb.get(out_dim, "bias")?)
            } else {
                None
            };
            let lora_a = lora_vb.get_with_hints(
                (r, in_dim),
                "lora_A.weight",
                Init::Randn { mean: 0.0, stdev: 0.02 },
            )?;
            let lora_b = lora_vb.get_with_hints(
                (out_dim, r),
                "lora_B.weight",
                Init::Const(0.0),
            )?;
            Ok(Self {
                weight,
                bias,
                lora_a,
                lora_b,
                scale: alpha / r.max(1) as f64,
            })
        }

        pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
            let (b, t, k) = x.dims3()?;
            let x2d = x.reshape((b * t, k))?;
            let mut out = x2d.matmul(&self.weight.t()?)?;
            if let Some(bias) = &self.bias {
                out = out.broadcast_add(bias)?;
            }
            let delta = x2d.matmul(&self.lora_a.t()?)?.matmul(&self.lora_b.t()?)?;
            let out = (out + (delta * self.scale)?)?;
            let out_dim = out.dim(1)?;
            out.reshape((b, t, out_dim))
        }
    }

    fn repeat_kv(x: Tensor, n_rep: usize) -> Result<Tensor> {
        if n_rep == 1 {
            return Ok(x);
        }
        let (b, n_kv, t, d) = x.dims4()?;
        x.unsqueeze(2)?
            .expand((b, n_kv, n_rep, t, d))?
            .reshape((b, n_kv * n_rep, t, d))
    }

    pub struct QwenGqaAttention {
        q_proj: LoraLinear,
        k_proj: LoraLinear,
        v_proj: LoraLinear,
        o_proj: LoraLinear,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    }

    impl QwenGqaAttention {
        pub fn load(
            cfg: &QwenConfig,
            lora_r: usize,
            lora_alpha: f64,
            base_vb: VarBuilder,
            lora_vb: VarBuilder,
        ) -> Result<Self> {
            let h = cfg.hidden_size;
            let head_dim = h / cfg.num_heads;
            let kv_dim = cfg.num_kv_heads * head_dim;
            Ok(Self {
                q_proj: LoraLinear::load(h, h, true, lora_r, lora_alpha, base_vb.pp("q_proj"), lora_vb.pp("q_proj"))?,
                k_proj: LoraLinear::load(h, kv_dim, true, lora_r, lora_alpha, base_vb.pp("k_proj"), lora_vb.pp("k_proj"))?,
                v_proj: LoraLinear::load(h, kv_dim, true, lora_r, lora_alpha, base_vb.pp("v_proj"), lora_vb.pp("v_proj"))?,
                o_proj: LoraLinear::load(h, h, false, lora_r, lora_alpha, base_vb.pp("o_proj"), lora_vb.pp("o_proj"))?,
                num_heads: cfg.num_heads,
                num_kv_heads: cfg.num_kv_heads,
                head_dim,
            })
        }

        pub fn forward(&self, x: &Tensor, rope: &RotaryEmbedding, mask: &Tensor) -> Result<Tensor> {
            let (b, t, h) = x.dims3()?;
            let q = self.q_proj.forward(x)?.reshape((b, t, self.num_heads, self.head_dim))?.transpose(1, 2)?;
            let k = self.k_proj.forward(x)?.reshape((b, t, self.num_kv_heads, self.head_dim))?.transpose(1, 2)?;
            let v = self.v_proj.forward(x)?.reshape((b, t, self.num_kv_heads, self.head_dim))?.transpose(1, 2)?;

            let q = rope.apply(&q, t)?;
            let k = rope.apply(&k, t)?;
            let n_rep = self.num_heads / self.num_kv_heads;
            let k = repeat_kv(k, n_rep)?;
            let v = repeat_kv(v, n_rep)?;

            let scale = 1.0 / (self.head_dim as f64).sqrt();
            let attn = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
            let attn = attn.broadcast_add(mask)?;
            let attn = candle_nn::ops::softmax(&attn, candle_core::D::Minus1)?;
            let out = attn.matmul(&v)?.transpose(1, 2)?.reshape((b, t, h))?;
            self.o_proj.forward(&out)
        }
    }

    pub struct QwenBlock {
        input_layernorm: RmsNorm,
        self_attn: QwenGqaAttention,
        post_attention_layernorm: RmsNorm,
        mlp: SwiGluMlp,
    }

    impl QwenBlock {
        pub fn load(
            cfg: &QwenConfig,
            lora_r: usize,
            lora_alpha: f64,
            base_vb: VarBuilder,
            lora_vb: VarBuilder,
        ) -> Result<Self> {
            let spec = crate::ModelSpec {
                name: "qwen2.5-0.5b".to_string(),
                vocab_size: cfg.vocab_size,
                hidden_size: cfg.hidden_size,
                num_layers: cfg.num_layers,
                num_heads: cfg.num_heads,
                intermediate_size: cfg.intermediate_size,
                max_seq_len: cfg.max_seq_len,
                tie_word_embeddings: cfg.tie_word_embeddings,
            };
            Ok(Self {
                input_layernorm: RmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, base_vb.pp("input_layernorm"))?,
                self_attn: QwenGqaAttention::load(cfg, lora_r, lora_alpha, base_vb.pp("self_attn"), lora_vb.pp("self_attn"))?,
                post_attention_layernorm: RmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, base_vb.pp("post_attention_layernorm"))?,
                mlp: SwiGluMlp::load(&spec, base_vb.pp("mlp"))?,
            })
        }

        pub fn forward(&self, x: &Tensor, rope: &RotaryEmbedding, mask: &Tensor) -> Result<Tensor> {
            let residual = x;
            let h = self.input_layernorm.forward(x)?;
            let h = self.self_attn.forward(&h, rope, mask)?;
            let x = (residual + h)?;
            let residual = &x;
            let h = self.post_attention_layernorm.forward(&x)?;
            let h = self.mlp.forward(&h)?;
            residual + h
        }
    }

    pub struct QwenForCausalLM {
        embed_tokens: Embedding,
        layers: Vec<QwenBlock>,
        norm: RmsNorm,
        rope: RotaryEmbedding,
        /// (index of the layer it follows, block). Empty unless `attach_brain_stacks` was called.
        #[cfg(feature = "brain_stack")]
        stacks: Vec<(usize, crate::brain_stack::BrainFilterStack)>,
    }

    impl QwenForCausalLM {
        pub fn load(
            cfg: &QwenConfig,
            lora_r: usize,
            lora_alpha: f64,
            base_vb: VarBuilder,
            lora_vb: VarBuilder,
            dtype: DType,
            dev: &Device,
        ) -> Result<Self> {
            let bm = base_vb.pp("model");
            let lm = lora_vb.pp("model");
            let embed_tokens = embedding(cfg.vocab_size, cfg.hidden_size, bm.pp("embed_tokens"))?;
            let mut layers = Vec::with_capacity(cfg.num_layers);
            for i in 0..cfg.num_layers {
                let name = format!("layers.{i}");
                layers.push(QwenBlock::load(cfg, lora_r, lora_alpha, bm.pp(&name), lm.pp(&name))?);
            }
            let norm = RmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, bm.pp("norm"))?;
            let head_dim = cfg.hidden_size / cfg.num_heads;
            let rope = RotaryEmbedding::new(head_dim, cfg.max_seq_len, cfg.rope_theta, dtype, dev)?;
            Ok(Self {
                embed_tokens,
                layers,
                norm,
                rope,
                #[cfg(feature = "brain_stack")]
                stacks: Vec::new(),
            })
        }

        /// Injects a trainable `BrainFilterStack` after every `every`-th decoder layer, strictly
        /// between two layers (never after the last one). Variables are created in `vb`, which
        /// must be the LoRA VarMap, so they are optimised, checkpointed and NaN-guarded like LoRA.
        /// Each block starts as the identity (zero-init), so the base model is undisturbed at step 0.
        #[cfg(feature = "brain_stack")]
        pub fn attach_brain_stacks(&mut self, vb: VarBuilder, every: usize, bottleneck: usize) -> Result<usize> {
            if every == 0 {
                return Ok(0);
            }
            let hidden = self.embed_tokens.embeddings().dim(1)?;
            let n_layers = self.layers.len();
            for i in 0..n_layers {
                if (i + 1) % every == 0 && i + 1 < n_layers {
                    let block = crate::brain_stack::BrainFilterStack::new(
                        hidden,
                        bottleneck,
                        vb.pp(format!("stack{i}")),
                    )?;
                    self.stacks.push((i, block));
                }
            }
            Ok(self.stacks.len())
        }

        fn causal_mask(seq_len: usize, dtype: DType, dev: &Device) -> Result<Tensor> {
            let mask: Vec<f32> = (0..seq_len)
                .flat_map(|i| (0..seq_len).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 }))
                .collect();
            Tensor::from_vec(mask, (1, 1, seq_len, seq_len), dev)?.to_dtype(dtype)
        }

        /// Token ids `(B, T)` -> embeddings `(B, T, H)`.
        pub fn embed(&self, input_ids: &Tensor) -> Result<Tensor> {
            self.embed_tokens.forward(input_ids)
        }

        pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
            let x = self.embed(input_ids)?;
            self.forward_embeds(&x)
        }

        /// Runs the decoder on embeddings `(B, T, H)`, which may contain non-token vectors such as an
        /// image token from the vision projector. Returns logits `(B, T, vocab)`.
        pub fn forward_embeds(&self, embeds: &Tensor) -> Result<Tensor> {
            let t = embeds.dim(1)?;
            let mut x = embeds.clone();
            let mask = Self::causal_mask(t, x.dtype(), x.device())?;
            for (i, layer) in self.layers.iter().enumerate() {
                x = layer.forward(&x, &self.rope, &mask)?;
                #[cfg(feature = "brain_stack")]
                {
                    if let Some((_, block)) = self.stacks.iter().find(|(j, _)| *j == i) {
                        x = block.forward(&x)?;
                    }
                }
            }
            let x = self.norm.forward(&x)?;
            let (b, t, h) = x.dims3()?;
            let w_t = self.embed_tokens.embeddings().t()?;
            let logits = x.reshape((b * t, h))?.matmul(&w_t)?;
            let v = logits.dim(1)?;
            logits.reshape((b, t, v))
        }
    }

    /// Dtype policy. Tesla T4 (SM 7.5) has no native BF16, so BF16 is refused outright.
    fn select_dtype(requested: &str, is_cuda: bool) -> std::result::Result<DType, String> {
        match requested {
            "bf16" => Err("dtype bf16 is disabled: Tesla T4 (SM 7.5) has no native BF16; use f16".to_string()),
            "f16" => Ok(if is_cuda { DType::F16 } else { DType::F32 }),
            "f32" => Ok(DType::F32),
            other => Err(format!("unknown dtype '{other}' (expected f16|f32)")),
        }
    }

    fn unix_nanos() -> u128 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    }

    /// Moves a corrupt artifact into `out_dir/quarantine/<nanos>/` (never deletes it).
    fn quarantine(out_dir: &Path, items: &[PathBuf], reason: &str) -> std::result::Result<(), String> {
        let qdir = out_dir.join("quarantine").join(unix_nanos().to_string());
        fs::create_dir_all(&qdir).map_err(|e| format!("create quarantine: {e}"))?;
        for src in items {
            if !src.exists() {
                continue;
            }
            let name = src
                .file_name()
                .map(|n| n.to_os_string())
                .unwrap_or_else(|| "artifact".into());
            fs::rename(src, qdir.join(name)).map_err(|e| format!("quarantine {}: {e}", src.display()))?;
        }
        fs::write(qdir.join("REASON.txt"), format!("{reason}\n"))
            .map_err(|e| format!("write quarantine reason: {e}"))?;
        xdp_logging::warn!("[QUARANTINE] {} -> {} ({reason})", out_dir.display(), qdir.display());
        Ok(())
    }

    /// True when every element of the tensor is finite.
    fn tensor_finite(t: &Tensor) -> std::result::Result<bool, String> {
        let s = t
            .to_dtype(DType::F32)
            .and_then(|x| x.abs())
            .and_then(|x| x.sum_all())
            .and_then(|x| x.to_scalar::<f32>())
            .map_err(|e| format!("finite check: {e}"))?;
        Ok(s.is_finite())
    }

    fn vars_finite(vars: &[Var]) -> std::result::Result<bool, String> {
        for v in vars {
            let t: &Tensor = v;
            if !tensor_finite(t)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Picks the newest intact resume point. Candidates are the top-level run files first,
    /// then `checkpoints/checkpoint-NNN` newest-first. A candidate whose state JSON is
    /// malformed (e.g. NaN) or whose LoRA tensors contain NaN/Inf is moved to quarantine
    /// and skipped. Returns `(resume_point, any_candidate_existed)`.
    fn select_resume_point(
        out_dir: &Path,
        lora_file: &str,
        dev: &Device,
        num_layers: usize,
    ) -> std::result::Result<(Option<(ResumeState, PathBuf)>, bool), String> {
        let mut candidates: Vec<PathBuf> = vec![out_dir.to_path_buf()];
        let ck_root = out_dir.join("checkpoints");
        if ck_root.is_dir() {
            let mut ck: Vec<PathBuf> = fs::read_dir(&ck_root)
                .map_err(|e| format!("read checkpoints: {e}"))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.is_dir()
                        && p.file_name()
                            .map_or(false, |n| n.to_string_lossy().starts_with("checkpoint-"))
                })
                .collect();
            let step_of = |p: &PathBuf| -> u64 {
                p.file_name()
                    .map(|n| n.to_string_lossy().trim_start_matches("checkpoint-").to_string())
                    .and_then(|n| n.parse::<u64>().ok())
                    .unwrap_or(0)
            };
            ck.sort_by_key(|p| std::cmp::Reverse(step_of(p)));
            candidates.extend(ck);
        }

        let mut seen = false;
        for dir in candidates {
            let is_top = dir.as_path() == out_dir;
            let state_path = dir.join("resume_state.json");
            let lora_path = if dir.join(lora_file).exists() || lora_file != "lora_default.safetensors" {
                dir.join(lora_file)
            } else {
                dir.join("lora_adapter.safetensors") // legacy name of the default adapter
            };
            if !state_path.exists() && !lora_path.exists() {
                continue;
            }
            seen = true;
            let bad_items: Vec<PathBuf> = if is_top {
                vec![state_path.clone(), lora_path.clone()]
            } else {
                vec![dir.clone()]
            };

            let raw = match fs::read_to_string(&state_path) {
                Ok(r) => r,
                Err(e) => {
                    quarantine(out_dir, &bad_items, &format!("unreadable resume_state.json: {e}"))?;
                    continue;
                }
            };
            let state = match ResumeState::from_json(&raw) {
                Some(s) => s,
                None => {
                    quarantine(out_dir, &bad_items, "resume_state.json is malformed or contains NaN")?;
                    continue;
                }
            };
            if state.num_layers != num_layers {
                return Err(format!(
                    "resume_state num_layers {} != model num_layers {num_layers}; refusing to resume",
                    state.num_layers
                ));
            }
            let finite = match candle_core::safetensors::load(&lora_path, dev) {
                Ok(map) => {
                    let mut ok = true;
                    for t in map.values() {
                        if !tensor_finite(t)? {
                            ok = false;
                            break;
                        }
                    }
                    ok
                }
                Err(e) => {
                    quarantine(out_dir, &bad_items, &format!("unreadable LoRA checkpoint: {e}"))?;
                    continue;
                }
            };
            if !finite {
                quarantine(out_dir, &bad_items, "LoRA weights contain NaN/Inf")?;
                continue;
            }
            return Ok((Some((state, lora_path)), true));
        }
        Ok((None, seen))
    }

    /// Mean validation loss over up to `max_batches` deterministic windows of the frozen val
    /// shard. Returns `None` (never NaN) when the value is not finite.
    fn eval_val_loss(
        model: &QwenForCausalLM,
        vt: &[u32],
        seq_len: usize,
        max_batches: usize,
        dev: &Device,
    ) -> candle_core::Result<Option<f32>> {
        if vt.len() <= seq_len + 1 || max_batches == 0 {
            return Ok(None);
        }
        let n = ((vt.len() - 1) / seq_len).clamp(1, max_batches);
        let mut batcher = ShardBatcher::new(vt, 0);
        let mut sum = 0f64;
        for _ in 0..n {
            let (vx, vy) = batcher.next_batch(1, seq_len);
            let x = Tensor::from_vec(vx, (1, seq_len), dev)?;
            let y = Tensor::from_vec(vy, (1, seq_len), dev)?;
            let l = cross_entropy_loss_f32(&model.forward(&x)?, &y)?.to_scalar::<f32>()?;
            if !l.is_finite() {
                return Ok(None);
            }
            sum += l as f64;
        }
        Ok(Some((sum / n as f64) as f32))
    }

    fn jnum(v: f64) -> String {
        if v.is_finite() {
            format!("{v:.8}")
        } else {
            "null".to_string()
        }
    }

    /// One `qwen_step` record. Matches `schemas/telemetry.schema.json#/$defs/qwen_step`.
    /// `rollback` is true when the optimizer update for this step was discarded.
    #[allow(clippy::too_many_arguments)]
    fn qwen_step_line(
        step: usize,
        train_loss: f32,
        val_loss: Option<f32>,
        lr: f64,
        tok_per_s: f64,
        loss_scale: f64,
        dtype: &str,
        device: &str,
        skip_reason: Option<&str>,
        grad_norm: f64,
        lora_r: usize,
        num_layers: usize,
    ) -> String {
        let val_s = match val_loss {
            Some(v) => jnum(v as f64),
            None => "null".to_string(),
        };
        let (skipped, reason_s) = match skip_reason {
            Some(r) => (true, format!("\"{r}\"")),
            None => (false, "null".to_string()),
        };
        let nonfinite = !train_loss.is_finite();
        format!(
            "{{\"type\":\"qwen_step\",\"step\":{step},\"model\":\"qwen2.5-0.5b\",\"lora_r\":{lora_r},\
             \"train_loss\":{},\"val_loss\":{val_s},\"lr\":{},\"tok_per_s\":{},\"loss_scale\":{},\
             \"dtype\":\"{dtype}\",\"device\":\"{device}\",\"device_fallback\":false,\
             \"rollback\":{skipped},\"skipped\":{skipped},\"skip_reason\":{reason_s},\
             \"grad_norm\":{},\"nonfinite\":{nonfinite},\"num_layers\":{num_layers}}}\n",
            jnum(train_loss as f64),
            jnum(lr),
            jnum(tok_per_s),
            jnum(loss_scale),
            jnum(grad_norm),
        )
    }

    /// Adds micro-batch gradients into `acc`, variable by variable. The caller scales the loss.
    fn accumulate_grads(
        acc: &mut Option<candle_core::backprop::GradStore>,
        new: candle_core::backprop::GradStore,
        vars: &[candle_core::Var],
    ) -> std::result::Result<(), String> {
        match acc {
            None => *acc = Some(new),
            Some(a) => {
                for v in vars {
                    let t = v.as_tensor();
                    if let Some(g) = new.get(t) {
                        let summed = match a.get(t) {
                            Some(prev) => prev.add(g).map_err(|e| format!("grad accumulate: {e}"))?,
                            None => g.clone(),
                        };
                        a.insert(t, summed);
                    }
                }
            }
        }
        Ok(())
    }

    pub fn run_qwen_train(cfg: &QwenTrainConfig) -> std::result::Result<(), String> {
        fs::create_dir_all(&cfg.out_dir).map_err(|e| format!("create out_dir: {e}"))?;
        let base_st = cfg.model_dir.join("model.safetensors");
        if !base_st.exists() {
            return Err(format!("missing base weights: {}", base_st.display()));
        }
        let lora_file = cfg.lora_file_name();
        let lora_prefix = cfg.lora_prefix();
        let lora_path = cfg.out_dir.join(&lora_file);
        let state_path = cfg.out_dir.join("resume_state.json");
        let tel_path = cfg.out_dir.join("telemetry.jsonl");

        let mut extra_devices: Vec<Device> = Vec::new();
        let dev = match cfg.device.as_str() {
            "cuda" | "gpu" => {
                #[cfg(feature = "cuda")]
                {
                    let mut all_devs = Vec::new();
                    for i in 0..8 {
                        match Device::new_cuda(i) {
                            Ok(d) => all_devs.push(d),
                            Err(_) => break,
                        }
                    }
                    if all_devs.is_empty() {
                        return Err("cuda init failed: no CUDA devices found".to_string());
                    }
                    let n = all_devs.len();
                    xdp_logging::println!("[CUDA] detected {n} GPU(s); Data Parallel {}", if n > 1 { "ENABLED" } else { "single-GPU" });
                    let primary = all_devs.remove(0);
                    extra_devices = all_devs;
                    primary
                }
                #[cfg(not(feature = "cuda"))]
                {
                    return Err(
                        "GPU requested, but binary was built without `--features cuda`. \
                         Rebuild with `cargo build --release -p trainer --bin ttb-train --features cuda`."
                            .to_string(),
                    );
                }
            }
            "cpu" => Device::Cpu,
            other => return Err(format!("unknown device '{other}' (expected cuda|gpu|cpu)")),
        };

        let dtype = select_dtype(&cfg.dtype, dev.is_cuda())?;
        let dtype_name = if dtype == DType::F16 { "f16" } else { "f32" };
        let num_gpus = 1 + extra_devices.len();
        let device_name = if dev.is_cuda() {
            if num_gpus > 1 { format!("cuda:0..{}", num_gpus - 1) } else { "cuda:0".to_string() }
        } else {
            "cpu".to_string()
        };
        let device_name: &str = Box::leak(device_name.into_boxed_str());
        let qcfg = QwenConfig::from_model_dir(&cfg.model_dir);
        xdp_logging::println!(
            "[MODEL] loaded config: layers={} hidden={} heads={} kv_heads={} inter={} vocab={}",
            qcfg.num_layers, qcfg.hidden_size, qcfg.num_heads, qcfg.num_kv_heads, qcfg.intermediate_size, qcfg.vocab_size
        );

        // Each shard must fit at least MIN_SHARD_FACTOR full batch windows, and every id must be in vocab.
        let window = cfg.batch_size * (cfg.seq_len + 1);
        let min_train = MIN_SHARD_FACTOR * window;
        let tokens = read_u32_shard_checked(&cfg.train_shard, qcfg.vocab_size, min_train)
            .map_err(|e| format!("train shard {}: {e}", cfg.train_shard.display()))?;
        let mut replay_bank = crate::replay::ReplayBank::open(
            &cfg.out_dir.join("replay"),
            &cfg.replay_dirs,
            cfg.seq_len + 1,
            4096,
        )?;
        replay_bank.absorb_once(&cfg.modality, &tokens, cfg.seed)?;
        xdp_logging::println!("[REPLAY] modalities available: {:?} | current: {} | ratio {}", replay_bank.modalities(), cfg.modality, cfg.replay_ratio);
        let val_tokens = match &cfg.val_shard {
            Some(p) => Some(
                read_u32_shard_checked(p, qcfg.vocab_size, cfg.seq_len + 2)
                    .map_err(|e| format!("val shard {}: {e}", p.display()))?,
            ),
            None => None,
        };

        let (resume_point, any_candidate) = if cfg.resume {
            select_resume_point(&cfg.out_dir, &lora_file, &dev, qcfg.num_layers)?
        } else {
            (None, false)
        };
        if cfg.resume && resume_point.is_none() && any_candidate {
            return Err(
                "--resume: every checkpoint was corrupt (NaN/Inf) and was moved to quarantine/; \
                 nothing valid to resume from"
                    .to_string(),
            );
        }
        if cfg.resume && resume_point.is_none() {
            xdp_logging::println!("[RESUME] no previous run found in {}; starting fresh", cfg.out_dir.display());
        }
        let mut resume_state = match &resume_point {
            Some((s, _)) => s.clone(),
            None => ResumeState {
                step: 0,
                data_offset: 0,
                seed: cfg.seed,
                num_layers: qcfg.num_layers,
            },
        };

        let base_vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[base_st.clone()], dtype, &dev)
                .map_err(|e| format!("load base safetensors: {e}"))?
        };
        let mut lora_map = VarMap::new();
        let lora_vb = { let vb = VarBuilder::from_varmap(&lora_map, dtype, &dev); match lora_prefix.as_deref() { Some(p) => vb.pp(p), None => vb } };
        #[allow(unused_mut)]
        let mut model = QwenForCausalLM::load(&qcfg, cfg.lora_r, cfg.lora_alpha, base_vb, lora_vb, dtype, &dev)
            .map_err(|e| format!("load Qwen2.5-0.5B model: {e}"))?;

        #[cfg(feature = "brain_stack")]
        {
            let n = model
                .attach_brain_stacks(
                    { let vb = VarBuilder::from_varmap(&lora_map, dtype, &dev); match lora_prefix.as_deref() { Some(p) => vb.pp(p), None => vb } },
                    cfg.brain_every,
                    cfg.brain_bottleneck,
                )
                .map_err(|e| format!("attach brain stacks: {e}"))?;
            if n > 0 {
                xdp_logging::println!("[BRAIN] {n} BrainFilterStack block(s) attached, every {} layers", cfg.brain_every);
            }
        }
        #[cfg(not(feature = "brain_stack"))]
        {
            if cfg.brain_every > 0 {
                return Err("--brain-every needs a build with `--features brain_stack`".to_string());
            }
        }

        if let Some((_, p)) = &resume_point {
            lora_map
                .load(p)
                .map_err(|e| format!("load LoRA adapter {}: {e}", p.display()))?;
        }

        // The optimizer gets only this adapter's variables (sorted by key for deterministic DP sync).
        let vars: Vec<candle_core::Var> = {
            let data = lora_map.data().lock().map_err(|_| "LoRA var map lock poisoned".to_string())?;
            let mut entries: Vec<(String, candle_core::Var)> = data
                .iter()
                .filter(|(k, _)| match lora_prefix.as_deref() {
                    Some(p) => k.starts_with(&format!("{p}.")),
                    None => true,
                })
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            entries.into_iter().map(|(_, v)| v).collect()
        };
        if vars.is_empty() {
            return Err(format!("adapter {:?} has no trainable variables", cfg.adapter));
        }

        // Build replica models for any additional CUDA GPUs (Data Parallel).
        struct GpuReplica {
            dev: Device,
            model: QwenForCausalLM,
            vars: Vec<candle_core::Var>,
        }
        let mut replicas: Vec<GpuReplica> = Vec::with_capacity(extra_devices.len());
        if !extra_devices.is_empty() {
            let sync_path = cfg.out_dir.join(".dp_init_sync.safetensors");
            lora_map
                .save(&sync_path)
                .map_err(|e| format!("dp sync save: {e}"))?;
            for (idx, rdev) in extra_devices.into_iter().enumerate() {
                let rbase_vb = unsafe {
                    VarBuilder::from_mmaped_safetensors(&[base_st.clone()], dtype, &rdev)
                        .map_err(|e| format!("dp cuda:{} load base: {e}", idx + 1))?
                };
                let mut rmap = VarMap::new();
                let rvb = { let vb = VarBuilder::from_varmap(&rmap, dtype, &rdev); match lora_prefix.as_deref() { Some(p) => vb.pp(p), None => vb } };
                #[allow(unused_mut)]
                let mut rmodel = QwenForCausalLM::load(&qcfg, cfg.lora_r, cfg.lora_alpha, rbase_vb, rvb, dtype, &rdev)
                    .map_err(|e| format!("dp cuda:{} load Qwen: {e}", idx + 1))?;
                #[cfg(feature = "brain_stack")]
                {
                    rmodel
                        .attach_brain_stacks(
                            { let vb = VarBuilder::from_varmap(&rmap, dtype, &rdev); match lora_prefix.as_deref() { Some(p) => vb.pp(p), None => vb } },
                            cfg.brain_every,
                            cfg.brain_bottleneck,
                        )
                        .map_err(|e| format!("dp cuda:{} attach brain stacks: {e}", idx + 1))?;
                }
                rmap.load(&sync_path)
                    .map_err(|e| format!("dp cuda:{} load synced LoRA: {e}", idx + 1))?;
                let rvars: Vec<candle_core::Var> = {
                    let rdata = rmap.data().lock().map_err(|_| format!("dp cuda:{} var map lock poisoned", idx + 1))?;
                    let mut rentries: Vec<(String, candle_core::Var)> = rdata
                        .iter()
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect();
                    rentries.sort_by(|a, b| a.0.cmp(&b.0));
                    rentries.into_iter().map(|(_, v)| v).collect()
                };
                if rvars.len() != vars.len() {
                    return Err(format!("dp cuda:{} var count mismatch: {} != {}", idx + 1, rvars.len(), vars.len()));
                }
                replicas.push(GpuReplica { dev: rdev, model: rmodel, vars: rvars });
            }
            let _ = fs::remove_file(&sync_path);
            xdp_logging::println!("[CUDA] Data Parallel ready across {} GPUs (effective batch = {})", num_gpus, cfg.batch_size * num_gpus);
        }
        let mut opt = AdamW::new(
            vars.clone(),
            ParamsAdamW {
                lr: cfg.peak_lr,
                weight_decay: cfg.weight_decay,
                ..Default::default()
            },
        )
        .map_err(|e| format!("adamw init failed: {e}"))?;

        let mut scaler = LossScaler {
            scale: cfg.init_loss_scale,
            min_scale: cfg.min_loss_scale,
            ..LossScaler::default()
        };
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
        let ckpts_root = cfg.out_dir.join("checkpoints");
        fs::create_dir_all(&ckpts_root).map_err(|e| format!("create checkpoints dir: {e}"))?;

        let save_structured = |step_num: usize,
                               train_loss: Option<f32>,
                               val_loss: Option<f32>,
                               lr: f64,
                               tok_per_s: f64,
                               lora_map: &VarMap,
                               state: &ResumeState|
         -> std::result::Result<(), String> {
            let tag = format!("checkpoint-{step_num:03}");
            let dir = ckpts_root.join(&tag);
            fs::create_dir_all(&dir).map_err(|e| format!("create {tag}: {e}"))?;
            let step_lora = dir.join(&lora_file);
            let step_state = dir.join("resume_state.json");
            lora_map
                .save(&step_lora)
                .map_err(|e| format!("save {}: {e}", step_lora.display()))?;
            fs::write(&step_state, state.to_json())
                .map_err(|e| format!("save {}: {e}", step_state.display()))?;

            // Top-level copies are what `--resume` reads first; keep them in sync.
            lora_map
                .save(&lora_path)
                .map_err(|e| format!("save latest {}: {e}", lora_path.display()))?;
            fs::write(&state_path, state.to_json())
                .map_err(|e| format!("save latest {}: {e}", state_path.display()))?;

            let fmt_opt = |v: Option<f32>| match v {
                Some(x) if x.is_finite() => format!("{x:.6}"),
                _ => "null".to_string(),
            };
            let meta_path = ckpts_root.join(format!("{tag}.txt"));
            let meta = format!(
                "step: {step_num}\ntrain_loss: {}\nval_loss: {}\nlr: {lr:.8}\ntok_per_s: {tok_per_s:.1}\ncheckpoint_dir: {}\n",
                fmt_opt(train_loss),
                fmt_opt(val_loss),
                dir.display()
            );
            fs::write(&meta_path, &meta).map_err(|e| format!("save {}: {e}", meta_path.display()))?;
            fs::write(ckpts_root.join("latest_checkpoint.txt"), format!("{}\n", dir.display()))
                .map_err(|e| format!("save latest_checkpoint.txt: {e}"))?;

            if let Some(repo) = &cfg.hf_repo {
                if std::env::var("HF_TOKEN").is_ok() {
                    let py = format!(
                        "import os; from huggingface_hub import HfApi; api=HfApi(token=os.environ['HF_TOKEN']); \
                         api.upload_folder(repo_id={repo:?}, folder_path={:?}, path_in_repo='checkpoints/{tag}', repo_type='model'); \
                         api.upload_file(repo_id={repo:?}, path_or_fileobj={:?}, path_in_repo='checkpoints/{tag}.txt', repo_type='model')",
                        dir.to_string_lossy(),
                        meta_path.to_string_lossy(),
                    );
                    let _ = std::process::Command::new("python3").args(["-c", &py]).status();
                } else {
                    xdp_logging::warn!("--hf-repo set but HF_TOKEN env var is missing; skipping upload for {tag}.");
                }
            }
            Ok(())
        };

        if resume_point.is_none() {
            save_structured(0, None, None, cfg.peak_lr, 0.0, &lora_map, &resume_state)?;
        }

        let mut last_val_loss: Option<f32> = None;
        let mut consecutive_skips = 0usize;
        let mut best_val = f32::INFINITY;
        let mut bad_evals = 0usize;
        let mut early_stop = false;
        let mut total_skips = 0usize;
        {
            let steps_this_run = (end_step - start_step) as u64;
            let eff = steps_this_run * cfg.batch_size as u64 * cfg.seq_len as u64;
            match cfg.token_cap {
                Some(cap) => xdp_logging::println!(
                    "[BUDGET] steps x batch x seq_len = {eff} tokens this run ({steps_this_run} steps) | theoretical cap {cap} tokens | {:.3}% of cap",
                    100.0 * eff as f64 / cap.max(1) as f64
                ),
                None => xdp_logging::println!("[BUDGET] steps x batch x seq_len = {eff} tokens this run ({steps_this_run} steps) | no cap set"),
            }
        }
        for step in start_step..end_step {
            let lr = cosine_lr(step, total_steps, cfg.warmup_steps, cfg.peak_lr, cfg.min_lr);
            opt.set_learning_rate(lr);

            let (mut x_vec, mut y_vec) = batcher.next_batch(cfg.batch_size, cfg.seq_len);
            replay_bank.mix(step as u64, &cfg.modality, &mut x_vec, &mut y_vec, cfg.batch_size, cfg.seq_len, cfg.replay_ratio);
            let mut extra_batches: Vec<(Vec<u32>, Vec<u32>)> = Vec::with_capacity(replicas.len());
            for _ in &replicas {
                extra_batches.push(batcher.next_batch(cfg.batch_size, cfg.seq_len));
            }

            let (loss_val, primary_grad_opt) = if replicas.is_empty() {
                // gradient accumulation: cfg.grad_accum micro-batches per optimizer step
                let accum = cfg.grad_accum.max(1);
                let mut acc: Option<candle_core::backprop::GradStore> = None;
                let mut loss_sum = 0.0f32;
                let mut finite = true;
                for micro in 0..accum {
                    let (xm, ym) = if micro == 0 {
                        (x_vec.clone(), y_vec.clone())
                    } else {
                        batcher.next_batch(cfg.batch_size, cfg.seq_len)
                    };
                    let x = Tensor::from_vec(xm, (cfg.batch_size, cfg.seq_len), &dev)
                        .map_err(|e| format!("tensor x: {e}"))?;
                    let y = Tensor::from_vec(ym, (cfg.batch_size, cfg.seq_len), &dev)
                        .map_err(|e| format!("tensor y: {e}"))?;
                    let logits = model.forward(&x).map_err(|e| format!("forward: {e}"))?;
                    let loss = cross_entropy_loss_f32(&logits, &y).map_err(|e| format!("loss: {e}"))?;
                    let lv = loss.to_scalar::<f32>().map_err(|e| format!("loss scalar: {e}"))?;
                    if !lv.is_finite() {
                        finite = false;
                        break;
                    }
                    loss_sum += lv / accum as f32;
                    let scaled = loss
                        .affine(scaler.scale / accum as f64, 0.0)
                        .map_err(|e| format!("scale loss: {e}"))?;
                    let g = scaled.backward().map_err(|e| format!("backward: {e}"))?;
                    Self::accumulate_grads(&mut acc, g, &vars)?;
                }
                if finite { (loss_sum, acc) } else { (f32::NAN, None) }
            } else {
                // Run forward + backward across all GPUs in parallel!
                let scale = scaler.scale;
                let (bs, sl) = (cfg.batch_size, cfg.seq_len);
                let (primary_res, extra_res) = std::thread::scope(|scope| {
                    let p_handle = scope.spawn(|| -> std::result::Result<(f32, Option<candle_core::backprop::GradStore>), String> {
                        let x = Tensor::from_vec(x_vec, (bs, sl), &dev).map_err(|e| format!("tensor x: {e}"))?;
                        let y = Tensor::from_vec(y_vec, (bs, sl), &dev).map_err(|e| format!("tensor y: {e}"))?;
                        let logits = model.forward(&x).map_err(|e| format!("forward: {e}"))?;
                        let loss = cross_entropy_loss_f32(&logits, &y).map_err(|e| format!("loss: {e}"))?;
                        let lv = loss.to_scalar::<f32>().map_err(|e| format!("loss scalar: {e}"))?;
                        let g = if lv.is_finite() {
                            let scaled = loss.affine(scale, 0.0).map_err(|e| format!("scale loss: {e}"))?;
                            Some(scaled.backward().map_err(|e| format!("backward: {e}"))?)
                        } else {
                            None
                        };
                        Ok((lv, g))
                    });
                    let e_handles: Vec<_> = replicas.iter().zip(extra_batches.into_iter()).map(|(rep, (ex, ey))| {
                        scope.spawn(move || -> std::result::Result<(f32, Option<candle_core::backprop::GradStore>), String> {
                            let x = Tensor::from_vec(ex, (bs, sl), &rep.dev).map_err(|e| format!("dp tensor x: {e}"))?;
                            let y = Tensor::from_vec(ey, (bs, sl), &rep.dev).map_err(|e| format!("dp tensor y: {e}"))?;
                            let logits = rep.model.forward(&x).map_err(|e| format!("dp forward: {e}"))?;
                            let loss = cross_entropy_loss_f32(&logits, &y).map_err(|e| format!("dp loss: {e}"))?;
                            let lv = loss.to_scalar::<f32>().map_err(|e| format!("dp loss scalar: {e}"))?;
                            let g = if lv.is_finite() {
                                let scaled = loss.affine(scale, 0.0).map_err(|e| format!("dp scale loss: {e}"))?;
                                Some(scaled.backward().map_err(|e| format!("dp backward: {e}"))?)
                            } else {
                                None
                            };
                            Ok((lv, g))
                        })
                    }).collect();
                    let p_out = p_handle.join().unwrap_or_else(|_| Err("dp primary thread panicked".to_string()));
                    let e_out: Vec<_> = e_handles.into_iter()
                        .map(|h| h.join().unwrap_or_else(|_| Err("dp worker thread panicked".to_string())))
                        .collect();
                    (p_out, e_out)
                });
                let (mut sum_loss, p_grad_opt) = primary_res?;
                let mut all_finite = sum_loss.is_finite() && p_grad_opt.is_some();
                let mut extra_grads = Vec::with_capacity(extra_res.len());
                for r in extra_res {
                    let (lv, g_opt) = r?;
                    sum_loss += lv;
                    if !lv.is_finite() || g_opt.is_none() {
                        all_finite = false;
                    }
                    extra_grads.push(g_opt);
                }
                let avg_loss = sum_loss / (num_gpus as f32);
                if !all_finite {
                    (avg_loss, None)
                } else {
                    let mut p_grads = p_grad_opt.unwrap();
                    let inv_n = 1.0 / (num_gpus as f64);
                    for (k, pvar) in vars.iter().enumerate() {
                        if let Some(pg) = p_grads.get(pvar).cloned() {
                            let mut acc = pg.to_device(&Device::Cpu).map_err(|e| format!("dp grad to cpu: {e}"))?;
                            for (ri, eg_opt) in extra_grads.iter().enumerate() {
                                if let Some(eg) = eg_opt.as_ref().and_then(|g| g.get(&replicas[ri].vars[k])) {
                                    let eg_cpu = eg.to_device(&Device::Cpu).map_err(|e| format!("dp rgrad to cpu: {e}"))?;
                                    acc = acc.add(&eg_cpu).map_err(|e| format!("dp grad add: {e}"))?;
                                }
                            }
                            let avg_cpu = acc.affine(inv_n, 0.0).map_err(|e| format!("dp grad mean: {e}"))?;
                            let avg_dev = avg_cpu.to_device(&dev).map_err(|e| format!("dp grad to cuda:0: {e}"))?;
                            let _ = p_grads.insert(pvar, avg_dev);
                        }
                    }
                    (avg_loss, Some(p_grads))
                }
            };

            // Guard: a non-finite loss or gradient skips the update entirely (weights untouched).
            let mut skip_reason: Option<&'static str> = None;
            let mut grad_norm = f64::NAN;
            if !loss_val.is_finite() || primary_grad_opt.is_none() {
                skip_reason = Some("non-finite loss");
            } else {
                let mut grads = primary_grad_opt.unwrap();
                match guard::guard_and_unscale(&vars, &mut grads, scaler.scale, cfg.grad_clip)
                    .map_err(|e| format!("grad guard: {e}"))?
                {
                    guard::GuardOutcome::Step { grad_norm: gn } => {
                        grad_norm = gn;
                        opt.step(&grads).map_err(|e| format!("opt step: {e}"))?;
                        // Sync updated LoRA weights from cuda:0 to all replica GPUs.
                        for rep in &replicas {
                            for (k, pvar) in vars.iter().enumerate() {
                                let t_cpu = pvar.as_tensor().to_device(&Device::Cpu)
                                    .map_err(|e| format!("dp sync var to cpu: {e}"))?;
                                let t_rep = t_cpu.to_device(&rep.dev)
                                    .map_err(|e| format!("dp sync var to replica: {e}"))?;
                                rep.vars[k].set(&t_rep)
                                    .map_err(|e| format!("dp sync var set: {e}"))?;
                            }
                        }
                    }
                    guard::GuardOutcome::Skip { reason } => skip_reason = Some(reason),
                }
            }
            let skipped = skip_reason.is_some();
            scaler.update(skipped);
            if let Some(reason) = skip_reason {
                total_skips += 1;
                consecutive_skips += 1;
                xdp_logging::warn!(
                    "[GUARD] step {}: update skipped ({reason}); loss_scale={:.1}",
                    step + 1,
                    scaler.scale
                );
                if consecutive_skips >= cfg.max_skips {
                    return Err(format!(
                        "training diverged: {consecutive_skips} consecutive skipped steps (last: {reason}); \
                         the last good checkpoint is kept on disk"
                    ));
                }
            } else {
                consecutive_skips = 0;
            }

            let next_step = step + 1;
            resume_state.step = next_step;
            resume_state.data_offset = batcher.offset;

            let is_log = next_step % cfg.log_every.max(1) == 0 || next_step == end_step;
            let is_save = next_step % cfg.save_every.max(1) == 0 || next_step == end_step;

            if is_log || skipped {
                let val_loss = match (&val_tokens, is_log) {
                    (Some(vt), true) => eval_val_loss(&model, vt, cfg.seq_len, cfg.val_batches, &dev)
                        .map_err(|e| format!("val loss: {e}"))?,
                    _ => None,
                };
                if val_loss.is_some() {
                    last_val_loss = val_loss;
                }
                if let Some(v) = val_loss {
                    if v < best_val {
                        best_val = v;
                        bad_evals = 0;
                        // Keep the best weights apart from the rolling checkpoints, so early stopping
                        // or a late bad save cannot replace the best model.
                        if let Err(e) = lora_map.save(&cfg.out_dir.join(format!("best_{lora_file}"))) {
                            xdp_logging::error!("could not save best adapter: {e}");
                        } else {
                            let _ = fs::write(
                                cfg.out_dir.join("best.txt"),
                                format!("step: {next_step}\nval_loss: {v:.6}\n"),
                            );
                        }
                    } else if cfg.patience > 0 {
                        bad_evals += 1;
                        xdp_logging::println!("[EARLY] val loss {v:.4} did not beat best {best_val:.4} ({bad_evals}/{})", cfg.patience);
                        if bad_evals >= cfg.patience {
                            early_stop = true;
                        }
                    }
                }
                let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
                let done = (next_step - start_step) as f64;
                let tok_per_s = done * (cfg.batch_size * cfg.seq_len) as f64 / elapsed;
                let line = qwen_step_line(
                    next_step,
                    loss_val,
                    val_loss,
                    lr,
                    tok_per_s,
                    scaler.scale,
                    dtype_name,
                    device_name,
                    skip_reason,
                    grad_norm,
                    cfg.lora_r,
                    qcfg.num_layers,
                );
                tel.write_all(line.as_bytes()).map_err(|e| format!("write telemetry: {e}"))?;
                xdp_logging::print!("{line}");
            }

            if early_stop {
                xdp_logging::println!("[EARLY] stopping at step {next_step}; best val loss {best_val:.4}");
                break;
            }
            if is_save {
                // Never persist weights that went non-finite; stop instead, keeping prior checkpoints.
                if !vars_finite(&vars)? {
                    return Err(format!(
                        "LoRA weights became non-finite at step {next_step}; no checkpoint written"
                    ));
                }
                let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
                let done = (next_step - start_step) as f64;
                let tok_per_s = done * (cfg.batch_size * cfg.seq_len) as f64 / elapsed;
                save_structured(
                    next_step,
                    if skipped { None } else { Some(loss_val) },
                    last_val_loss,
                    lr,
                    tok_per_s,
                    &lora_map,
                    &resume_state,
                )?;
            }
        }
        if total_skips > 0 {
            xdp_logging::warn!("[GUARD] run finished with {total_skips} skipped update(s)");
        }
        Ok(())
    }
}

#[cfg(feature = "candle")]
pub use inner::{run_qwen_train, LoraLinear, QwenBlock, QwenForCausalLM, QwenGqaAttention};

/// Stub when compiled without `--features candle` / `--features cuda`.
#[cfg(not(feature = "candle"))]
pub fn run_qwen_train(_cfg: &QwenTrainConfig) -> Result<(), String> {
    Err(
        "qwen-train requires the candle GPU backend. Compile on Kaggle T4 with: \
         cargo build --release -p trainer --bin ttb-train --features cuda"
            .to_string(),
    )
}
