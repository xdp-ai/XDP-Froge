//! Generic causal LM decoder built on `rt_core` building blocks.
//! Supports Qwen2, Llama, Mistral, and Custom 10M via `ModelConfig`.

use crate::{CausalLM, ModelConfig};
use candle_core::Var;
use rt_core::nn::{Embedding, Linear, LoRALinear, RmsNorm, RotaryEmbedding};
use rt_core::{DType, Device, Result, Tensor};

pub enum MaybeLoRA {
    Base(Linear),
    LoRA(LoRALinear),
}

pub struct KvCache {
    pub layers: Vec<Option<(candle_core::Tensor, candle_core::Tensor)>>,
    pub seq_len: usize,
}

fn causal_mask(
    query_len: usize,
    key_len: usize,
    start_pos: usize,
    dtype: candle_core::DType,
    device: &candle_core::Device,
) -> Result<candle_core::Tensor> {
    let mut data = vec![0f32; query_len * key_len];
    for i in 0..query_len {
        for j in (start_pos + i + 1)..key_len {
            data[i * key_len + j] = f32::NEG_INFINITY;
        }
    }
    let m = candle_core::Tensor::from_vec(data, (1, 1, query_len, key_len), device)?
        .to_dtype(dtype)?;
    Ok(m)
}

impl MaybeLoRA {
    pub fn forward_candle(&self, x: &candle_core::Tensor) -> Result<candle_core::Tensor> {
        self.forward_mode(x, true)
    }

    fn forward_mode(
        &self,
        x: &candle_core::Tensor,
        use_lora: bool,
    ) -> Result<candle_core::Tensor> {
        match self {
            Self::Base(l) => l.forward_candle(x),
            Self::LoRA(l) if use_lora => l.forward_candle(x),
            Self::LoRA(l) => l.base.forward_candle(x),
        }
    }

    pub fn base_weight_and_bias(
        &self,
    ) -> (&candle_core::Tensor, Option<&candle_core::Tensor>) {
        match self {
            Self::Base(l) => (&l.weight, l.bias.as_ref()),
            Self::LoRA(l) => (&l.base.weight, l.base.bias.as_ref()),
        }
    }

    pub fn inject(&mut self, r: usize, alpha: f64) -> Result<bool> {
        let base = match self {
            Self::Base(l) => Linear::new(l.weight.clone(), l.bias.clone()),
            Self::LoRA(_) => return Ok(false),
        };
        *self = Self::LoRA(LoRALinear::new(base, r, alpha)?);
        Ok(true)
    }

    pub fn merge(&mut self) -> Result<()> {
        if let Self::LoRA(l) = self {
            l.merge()?;
        }
        Ok(())
    }

    pub fn trainable_vars(&self) -> Vec<Var> {
        match self {
            Self::Base(_) => Vec::new(),
            Self::LoRA(l) => l.trainable_vars(),
        }
    }
}

struct Attention {
    q_proj: MaybeLoRA,
    k_proj: MaybeLoRA,
    v_proj: MaybeLoRA,
    o_proj: MaybeLoRA,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

impl Attention {
    fn load(cfg: &ModelConfig, vb: candle_nn::VarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let head_dim = cfg.head_dim();
        let kv_dim = cfg.kv_heads() * head_dim;
        let q_bias = cfg.attention_bias;
        Ok(Self {
            q_proj: MaybeLoRA::Base(Linear::load(h, h, q_bias, vb.pp("q_proj"))?),
            k_proj: MaybeLoRA::Base(Linear::load(h, kv_dim, q_bias, vb.pp("k_proj"))?),
            v_proj: MaybeLoRA::Base(Linear::load(h, kv_dim, q_bias, vb.pp("v_proj"))?),
            o_proj: MaybeLoRA::Base(Linear::load(h, h, false, vb.pp("o_proj"))?),
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.kv_heads(),
            head_dim,
        })
    }

    fn forward(
        &self,
        x: &candle_core::Tensor,
        rope: &RotaryEmbedding,
        start_pos: usize,
        past: Option<(&candle_core::Tensor, &candle_core::Tensor)>,
        use_lora: bool,
    ) -> Result<(candle_core::Tensor, candle_core::Tensor, candle_core::Tensor)> {
        let (b, s, _) = x.dims3()?;
        let q = self
            .q_proj
            .forward_mode(x, use_lora)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = self
            .k_proj
            .forward_mode(x, use_lora)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward_mode(x, use_lora)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;

        let q = rope.apply_at(&q, start_pos)?;
        let k = rope.apply_at(&k, start_pos)?;

        let (k, v) = match past {
            Some((past_k, past_v)) => (
                candle_core::Tensor::cat(&[past_k, &k], 2)?,
                candle_core::Tensor::cat(&[past_v, &v], 2)?,
            ),
            None => (k, v),
        };
        let new_cache = (k.clone(), v.clone());
        let key_len = k.dim(2)?;

        // Grouped-query attention repeat when kv_heads < num_heads
        let repeat = self.num_heads / self.num_kv_heads;
        let (k, v) = if repeat > 1 {
            let k = k
                .unsqueeze(2)?
                .expand((b, self.num_kv_heads, repeat, key_len, self.head_dim))?
                .reshape((b, self.num_heads, key_len, self.head_dim))?;
            let v = v
                .unsqueeze(2)?
                .expand((b, self.num_kv_heads, repeat, key_len, self.head_dim))?
                .reshape((b, self.num_heads, key_len, self.head_dim))?;
            (k, v)
        } else {
            (k, v)
        };

        // Keep Q/K/V matmul in native dtype (e.g. F16 on T4) to save activation VRAM;
        // promote only attention scores and softmax to F32 for numerical stability.
        let orig_dtype = q.dtype();
        let q_c = q.contiguous()?;
        let kt_c = k.t()?.contiguous()?;
        let v_c = v.contiguous()?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let attn_scores = q_c
            .matmul(&kt_c)?
            .to_dtype(candle_core::DType::F32)?
            .affine(scale, 0.0)?;
        let mask = causal_mask(
            s,
            key_len,
            start_pos,
            candle_core::DType::F32,
            attn_scores.device(),
        )?;
        let attn_scores = attn_scores.broadcast_add(&mask)?;
        let attn = candle_nn::ops::softmax_last_dim(&attn_scores)?.to_dtype(orig_dtype)?;
        let out = attn
            .matmul(&v_c)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.num_heads * self.head_dim))?;
        Ok((
            self.o_proj.forward_mode(&out, use_lora)?,
            new_cache.0,
            new_cache.1,
        ))
    }

    fn named_projs_mut(&mut self) -> Vec<(&'static str, &mut MaybeLoRA)> {
        vec![
            ("q_proj", &mut self.q_proj),
            ("k_proj", &mut self.k_proj),
            ("v_proj", &mut self.v_proj),
            ("o_proj", &mut self.o_proj),
        ]
    }
}

struct Mlp {
    gate_proj: MaybeLoRA,
    up_proj: MaybeLoRA,
    down_proj: MaybeLoRA,
}

impl Mlp {
    fn load(cfg: &ModelConfig, vb: candle_nn::VarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let i = cfg.intermediate_size;
        Ok(Self {
            gate_proj: MaybeLoRA::Base(Linear::load(h, i, false, vb.pp("gate_proj"))?),
            up_proj: MaybeLoRA::Base(Linear::load(h, i, false, vb.pp("up_proj"))?),
            down_proj: MaybeLoRA::Base(Linear::load(i, h, false, vb.pp("down_proj"))?),
        })
    }

    fn forward(&self, x: &candle_core::Tensor, use_lora: bool) -> Result<candle_core::Tensor> {
        let gate = candle_nn::ops::silu(&self.gate_proj.forward_mode(x, use_lora)?)?;
        let up = self.up_proj.forward_mode(x, use_lora)?;
        self.down_proj.forward_mode(&(gate * up)?, use_lora)
    }

    fn named_projs_mut(&mut self) -> Vec<(&'static str, &mut MaybeLoRA)> {
        vec![
            ("gate_proj", &mut self.gate_proj),
            ("up_proj", &mut self.up_proj),
            ("down_proj", &mut self.down_proj),
        ]
    }
}

struct DecoderLayer {
    input_norm: RmsNorm,
    attn: Attention,
    post_attn_norm: RmsNorm,
    mlp: Mlp,
}

impl DecoderLayer {
    fn load(cfg: &ModelConfig, vb: candle_nn::VarBuilder) -> Result<Self> {
        Ok(Self {
            input_norm: RmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?,
            attn: Attention::load(cfg, vb.pp("self_attn"))?,
            post_attn_norm: RmsNorm::load(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            mlp: Mlp::load(cfg, vb.pp("mlp"))?,
        })
    }

    fn forward(
        &self,
        x: &candle_core::Tensor,
        rope: &RotaryEmbedding,
        use_lora: bool,
    ) -> Result<candle_core::Tensor> {
        let h = self.input_norm.forward_candle(x)?;
        let (attention, _, _) = self.attn.forward(&h, rope, 0, None, use_lora)?;
        let x = x.broadcast_add(&attention)?;
        let h = self.post_attn_norm.forward_candle(&x)?;
        let x = x.broadcast_add(&self.mlp.forward(&h, use_lora)?)?;
        Ok(x)
    }

    fn forward_cached(
        &self,
        x: &candle_core::Tensor,
        rope: &RotaryEmbedding,
        start_pos: usize,
        past: Option<(&candle_core::Tensor, &candle_core::Tensor)>,
    ) -> Result<(candle_core::Tensor, candle_core::Tensor, candle_core::Tensor)> {
        let h = self.input_norm.forward_candle(x)?;
        let (attention, k, v) = self.attn.forward(&h, rope, start_pos, past, true)?;
        let x = x.broadcast_add(&attention)?;
        let h = self.post_attn_norm.forward_candle(&x)?;
        let x = x.broadcast_add(&self.mlp.forward(&h, true)?)?;
        Ok((x, k, v))
    }
}

pub struct GenericCausalLM {
    cfg: ModelConfig,
    embed_tokens: Embedding,
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
    lm_head: Option<Linear>,
    rope: RotaryEmbedding,
    device: Device,
}

impl GenericCausalLM {
    pub fn load(
        cfg: ModelConfig,
        vb: candle_nn::VarBuilder,
        dtype: DType,
        device: Device,
    ) -> Result<Self> {
        let vb_m = vb.pp("model");
        let embed_tokens = Embedding::load(cfg.vocab_size, cfg.hidden_size, vb_m.pp("embed_tokens"))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(DecoderLayer::load(&cfg, vb_m.pp(format!("layers.{i}")))?);
        }
        let norm = RmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, vb_m.pp("norm"))?;
        let lm_head = if cfg.tie_word_embeddings {
            None
        } else {
            Some(Linear::load(cfg.hidden_size, cfg.vocab_size, false, vb.pp("lm_head"))?)
        };
        let rope = RotaryEmbedding::new(
            cfg.head_dim(),
            cfg.max_position_embeddings,
            cfg.rope_theta,
            dtype,
            device,
        )?;
        Ok(Self {
            cfg,
            embed_tokens,
            layers,
            norm,
            lm_head,
            rope,
            device,
        })
    }
}

impl CausalLM for GenericCausalLM {
    fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    fn device(&self) -> Device {
        self.device
    }

    fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let mut x = self.embed_tokens.forward_candle(&input_ids.inner)?;
        for layer in &self.layers {
            x = layer.forward(&x, &self.rope, true)?;
        }
        x = self.norm.forward_candle(&x)?;
        let logits = match &self.lm_head {
            Some(head) => head.forward_candle(&x)?,
            None => x.broadcast_matmul(&self.embed_tokens.weight().t()?)?,
        };
        Ok(Tensor::from_candle(logits))
    }

    fn forward_base(&self, input_ids: &Tensor) -> Result<Tensor> {
        let mut x = self.embed_tokens.forward_candle(&input_ids.inner)?;
        for layer in &self.layers {
            x = layer.forward(&x, &self.rope, false)?;
        }
        x = self.norm.forward_candle(&x)?;
        let logits = match &self.lm_head {
            Some(head) => head.forward_candle(&x)?,
            None => x.broadcast_matmul(&self.embed_tokens.weight().t()?)?,
        };
        Ok(Tensor::from_candle(logits))
    }

    fn new_kv_cache(&self) -> KvCache {
        KvCache {
            layers: (0..self.layers.len()).map(|_| None).collect(),
            seq_len: 0,
        }
    }

    fn forward_cached(
        &self,
        input_ids: &Tensor,
        cache: &mut KvCache,
        start_pos: usize,
    ) -> Result<Tensor> {
        if start_pos != cache.seq_len || cache.layers.len() != self.layers.len() {
            return Err(rt_core::RtError::InvalidArg(format!(
                "KV cache mismatch: start_pos={start_pos}, cache_len={}, layers={}",
                cache.seq_len,
                cache.layers.len()
            )));
        }
        let (_, seq_len) = input_ids.inner.dims2()?;
        let mut x = self.embed_tokens.forward_candle(&input_ids.inner)?;
        for (index, layer) in self.layers.iter().enumerate() {
            let past = cache.layers[index]
                .as_ref()
                .map(|(k, v)| (k, v));
            let (next_x, k, v) =
                layer.forward_cached(&x, &self.rope, start_pos, past)?;
            cache.layers[index] = Some((k, v));
            x = next_x;
        }
        cache.seq_len += seq_len;
        x = self.norm.forward_candle(&x)?;
        let logits = match &self.lm_head {
            Some(head) => head.forward_candle(&x)?,
            None => x.broadcast_matmul(&self.embed_tokens.weight().t()?)?,
        };
        Ok(Tensor::from_candle(logits))
    }

    fn inject_lora(&mut self, targets: &[String], r: usize, alpha: f64) -> Result<usize> {
        let mut injected = 0;
        for layer in &mut self.layers {
            for (name, proj) in layer.attn.named_projs_mut() {
                if targets.iter().any(|t| t == name) && proj.inject(r, alpha)? {
                    injected += 1;
                }
            }
            for (name, proj) in layer.mlp.named_projs_mut() {
                if targets.iter().any(|t| t == name) && proj.inject(r, alpha)? {
                    injected += 1;
                }
            }
        }
        Ok(injected)
    }

    fn merge_lora(&mut self) -> Result<()> {
        for layer in &mut self.layers {
            for (_, proj) in layer.attn.named_projs_mut() {
                proj.merge()?;
            }
            for (_, proj) in layer.mlp.named_projs_mut() {
                proj.merge()?;
            }
        }
        Ok(())
    }

    fn trainable_vars(&self) -> Vec<Var> {
        let mut vars = Vec::new();
        for layer in &self.layers {
            for proj in [
                &layer.attn.q_proj,
                &layer.attn.k_proj,
                &layer.attn.v_proj,
                &layer.attn.o_proj,
                &layer.mlp.gate_proj,
                &layer.mlp.up_proj,
                &layer.mlp.down_proj,
            ] {
                vars.extend(proj.trainable_vars());
            }
        }
        vars
    }

    fn named_tensors(&self) -> std::collections::HashMap<String, candle_core::Tensor> {
        let mut map = std::collections::HashMap::new();
        map.insert(
            "model.embed_tokens.weight".to_string(),
            self.embed_tokens.weight().clone(),
        );
        for (i, layer) in self.layers.iter().enumerate() {
            let prefix = format!("model.layers.{i}");
            map.insert(
                format!("{prefix}.input_layernorm.weight"),
                layer.input_norm.weight().clone(),
            );
            map.insert(
                format!("{prefix}.post_attention_layernorm.weight"),
                layer.post_attn_norm.weight().clone(),
            );
            let projs = [
                ("self_attn.q_proj", &layer.attn.q_proj),
                ("self_attn.k_proj", &layer.attn.k_proj),
                ("self_attn.v_proj", &layer.attn.v_proj),
                ("self_attn.o_proj", &layer.attn.o_proj),
                ("mlp.gate_proj", &layer.mlp.gate_proj),
                ("mlp.up_proj", &layer.mlp.up_proj),
                ("mlp.down_proj", &layer.mlp.down_proj),
            ];
            for (name, proj) in projs {
                let (w, b) = proj.base_weight_and_bias();
                map.insert(format!("{prefix}.{name}.weight"), w.clone());
                if let Some(bias) = b {
                    map.insert(format!("{prefix}.{name}.bias"), bias.clone());
                }
            }
        }
        map.insert("model.norm.weight".to_string(), self.norm.weight().clone());
        if let Some(head) = &self.lm_head {
            map.insert("lm_head.weight".to_string(), head.weight.clone());
        }
        map
    }

    fn named_lora_tensors(&self) -> std::collections::HashMap<String, candle_core::Tensor> {
        let mut map = std::collections::HashMap::new();
        for (i, layer) in self.layers.iter().enumerate() {
            let prefix = format!("model.layers.{i}");
            map.insert(
                format!("{prefix}.input_layernorm.weight"),
                layer.input_norm.weight().clone(),
            );
            map.insert(
                format!("{prefix}.post_attention_layernorm.weight"),
                layer.post_attn_norm.weight().clone(),
            );
            let projs = [
                ("self_attn.q_proj", &layer.attn.q_proj),
                ("self_attn.k_proj", &layer.attn.k_proj),
                ("self_attn.v_proj", &layer.attn.v_proj),
                ("self_attn.o_proj", &layer.attn.o_proj),
                ("mlp.gate_proj", &layer.mlp.gate_proj),
                ("mlp.up_proj", &layer.mlp.up_proj),
                ("mlp.down_proj", &layer.mlp.down_proj),
            ];
            for (name, proj) in projs {
                if let MaybeLoRA::LoRA(l) = proj {
                    map.insert(format!("{prefix}.{name}.lora_a"), l.lora_a.as_tensor().clone());
                    map.insert(format!("{prefix}.{name}.lora_b"), l.lora_b.as_tensor().clone());
                }
            }
        }
        map
    }

    fn load_lora_safetensors(&mut self, path: &std::path::Path) -> Result<usize> {
        let dev = self.embed_tokens.weight().device().clone();
        let map = candle_core::safetensors::load(path, &candle_core::Device::Cpu)?;
        let mut loaded = 0usize;

        for (i, layer) in self.layers.iter_mut().enumerate() {
            let prefix = format!("model.layers.{i}");
            let projs = [
                ("self_attn.q_proj", &mut layer.attn.q_proj),
                ("self_attn.k_proj", &mut layer.attn.k_proj),
                ("self_attn.v_proj", &mut layer.attn.v_proj),
                ("self_attn.o_proj", &mut layer.attn.o_proj),
                ("mlp.gate_proj", &mut layer.mlp.gate_proj),
                ("mlp.up_proj", &mut layer.mlp.up_proj),
                ("mlp.down_proj", &mut layer.mlp.down_proj),
            ];
            for (name, proj) in projs {
                if let MaybeLoRA::LoRA(l) = proj {
                    let key_a = format!("{prefix}.{name}.lora_a");
                    let key_b = format!("{prefix}.{name}.lora_b");
                    if let (Some(a), Some(b)) = (map.get(&key_a), map.get(&key_b)) {
                        // Keep LoRA weights in F32 on load.
                        l.lora_a
                            .set(&a.to_dtype(candle_core::DType::F32)?.to_device(&dev)?)?;
                        l.lora_b
                            .set(&b.to_dtype(candle_core::DType::F32)?.to_device(&dev)?)?;
                        loaded += 1;
                    }
                }
            }
        }
        Ok(loaded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn named_tensors_includes_all_norms_and_attention_runs_f16() {
        let cfg = ModelConfig {
            model_type: "custom_lm".to_string(),
            vocab_size: 16,
            hidden_size: 8,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: Some(1),
            intermediate_size: 16,
            max_position_embeddings: 8,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            tie_word_embeddings: true,
            attention_bias: false,
        };
        let dev = candle_core::Device::Cpu;
        let vb = candle_nn::VarBuilder::from_tensors(HashMap::new(), candle_core::DType::F16, &dev);
        // Create explicit zero/one tensors so VarBuilder::from_tensors finds every key.
        let mut t = HashMap::new();
        t.insert("model.embed_tokens.weight".into(), candle_core::Tensor::ones((16, 8), candle_core::DType::F16, &dev).unwrap());
        t.insert("model.layers.0.input_layernorm.weight".into(), candle_core::Tensor::ones(8, candle_core::DType::F16, &dev).unwrap());
        t.insert("model.layers.0.self_attn.q_proj.weight".into(), candle_core::Tensor::ones((8, 8), candle_core::DType::F16, &dev).unwrap());
        t.insert("model.layers.0.self_attn.k_proj.weight".into(), candle_core::Tensor::ones((4, 8), candle_core::DType::F16, &dev).unwrap());
        t.insert("model.layers.0.self_attn.v_proj.weight".into(), candle_core::Tensor::ones((4, 8), candle_core::DType::F16, &dev).unwrap());
        t.insert("model.layers.0.self_attn.o_proj.weight".into(), candle_core::Tensor::ones((8, 8), candle_core::DType::F16, &dev).unwrap());
        t.insert("model.layers.0.post_attention_layernorm.weight".into(), candle_core::Tensor::ones(8, candle_core::DType::F16, &dev).unwrap());
        t.insert("model.layers.0.mlp.gate_proj.weight".into(), candle_core::Tensor::ones((16, 8), candle_core::DType::F16, &dev).unwrap());
        t.insert("model.layers.0.mlp.up_proj.weight".into(), candle_core::Tensor::ones((16, 8), candle_core::DType::F16, &dev).unwrap());
        t.insert("model.layers.0.mlp.down_proj.weight".into(), candle_core::Tensor::ones((8, 16), candle_core::DType::F16, &dev).unwrap());
        t.insert("model.norm.weight".into(), candle_core::Tensor::ones(8, candle_core::DType::F16, &dev).unwrap());
        let _ = vb;
        let vb = candle_nn::VarBuilder::from_tensors(t, candle_core::DType::F16, &dev);
        let model = GenericCausalLM::load(cfg, vb, DType::F16, Device::Cpu).unwrap();

        let names = model.named_tensors();
        assert!(names.contains_key("model.layers.0.input_layernorm.weight"));
        assert!(names.contains_key("model.layers.0.post_attention_layernorm.weight"));
        assert!(names.contains_key("model.norm.weight"));

        let ids = Tensor::from_u32(vec![0, 1, 2], &[1, 3], Device::Cpu).unwrap();
        let logits = model.forward(&ids).unwrap();
        assert_eq!(logits.shape(), vec![1, 3, 16]);
    }

    #[test]
    fn kv_cache_matches_full_recomputation_with_random_weights() {
        let dev = candle_core::Device::Cpu;
        let cfg: ModelConfig = serde_json::from_value(serde_json::json!({
            "model_type": "llama", "vocab_size": 16, "hidden_size": 8,
            "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
            "intermediate_size": 16, "max_position_embeddings": 16,
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": true
        }))
        .unwrap();
        let random = |shape: &[usize]| {
            candle_core::Tensor::randn(0f32, 0.5, shape.to_vec(), &dev).unwrap()
        };
        let mut t = std::collections::HashMap::new();
        t.insert("model.embed_tokens.weight".to_string(), random(&[16, 8]));
        t.insert("model.norm.weight".to_string(), random(&[8]));
        for i in 0..2 {
            for (name, shape) in [
                ("input_layernorm", vec![8]),
                ("post_attention_layernorm", vec![8]),
                ("self_attn.q_proj", vec![8, 8]),
                ("self_attn.k_proj", vec![4, 8]),
                ("self_attn.v_proj", vec![4, 8]),
                ("self_attn.o_proj", vec![8, 8]),
                ("mlp.gate_proj", vec![16, 8]),
                ("mlp.up_proj", vec![16, 8]),
                ("mlp.down_proj", vec![8, 16]),
            ] {
                t.insert(format!("model.layers.{i}.{name}.weight"), random(&shape));
            }
        }
        let vb = candle_nn::VarBuilder::from_tensors(t, candle_core::DType::F32, &dev);
        let model = GenericCausalLM::load(cfg, vb, DType::F32, Device::Cpu).unwrap();

        let ids = vec![3u32, 9, 1, 14, 5, 7, 2, 11];
        let flat = |x: &Tensor| x.inner.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let full = flat(&model
            .forward(&Tensor::from_u32(ids.clone(), &[1, ids.len()], Device::Cpu).unwrap())
            .unwrap());

        let mut cache = model.new_kv_cache();
        let prefix = Tensor::from_u32(ids[..3].to_vec(), &[1, 3], Device::Cpu).unwrap();
        let mut cached = flat(&model.forward_cached(&prefix, &mut cache, 0).unwrap());
        for &id in &ids[3..] {
            let next = Tensor::from_u32(vec![id], &[1, 1], Device::Cpu).unwrap();
            let start = cache.seq_len;
            cached.extend(flat(&model.forward_cached(&next, &mut cache, start).unwrap()));
        }
        assert_eq!(cached.len(), full.len());
        for (a, b) in cached.iter().zip(&full) {
            assert!((a - b).abs() < 1e-3 * (1.0 + b.abs()), "cached {a} != full {b}");
        }
        let start = cache.seq_len;
        let next = Tensor::from_u32(vec![1], &[1, 1], Device::Cpu).unwrap();
        assert!(model.forward_cached(&next, &mut cache, start - 1).is_err());
    }
}
