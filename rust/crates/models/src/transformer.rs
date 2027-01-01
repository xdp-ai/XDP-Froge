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
    use std::cell::RefCell;
    use std::collections::HashMap;

    thread_local! {
        static MASK_CACHE: RefCell<HashMap<(usize, usize, usize, candle_core::DType, String), candle_core::Tensor>> =
            RefCell::new(HashMap::new());
    }

    let dev_key = format!("{:?}", device.location());
    let key = (query_len, key_len, start_pos, dtype, dev_key);
    if let Some(cached) = MASK_CACHE.with(|c| c.borrow().get(&key).cloned()) {
        return Ok(cached);
    }

    let mut data = vec![0f32; query_len * key_len];
    for i in 0..query_len {
        for j in (start_pos + i + 1)..key_len {
            data[i * key_len + j] = f32::NEG_INFINITY;
        }
    }
    let m = candle_core::Tensor::from_vec(data, (1, 1, query_len, key_len), device)?
        .to_dtype(dtype)?;
    MASK_CACHE.with(|c| {
        let mut map = c.borrow_mut();
        if map.len() > 64 {
            map.clear();
        }
        map.insert(key, m.clone());
    });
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

    pub fn inject(&mut self, r: usize, alpha: f64, dropout: f64) -> Result<bool> {
        let base = match self {
            Self::Base(l) => Linear::new(l.weight.clone(), l.bias.clone()),
            Self::LoRA(_) => return Ok(false),
        };
        *self = Self::LoRA(LoRALinear::new_with_dropout(base, r, alpha, dropout, false)?);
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
    sliding_window: Option<usize>,
    attn_logit_softcapping: Option<f64>,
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
            sliding_window: cfg.sliding_window,
            attn_logit_softcapping: cfg.attn_logit_softcapping,
        })
    }

    fn sliding_mask(
        &self,
        query_len: usize,
        key_len: usize,
        start_pos: usize,
        dtype: candle_core::DType,
        device: &candle_core::Device,
    ) -> Result<candle_core::Tensor> {
        let window = self.sliding_window.unwrap_or(usize::MAX);
        let mut data = vec![0f32; query_len * key_len];
        for i in 0..query_len {
            let q_abs = start_pos + i;
            for j in 0..key_len {
                let k_abs = start_pos + j;
                // Causal: j <= i (relative), plus sliding window: k_abs >= q_abs - window
                if j > i || k_abs < q_abs.saturating_sub(window) {
                    data[i * key_len + j] = f32::NEG_INFINITY;
                }
            }
        }
        let m = candle_core::Tensor::from_vec(data, (1, 1, query_len, key_len), device)?
            .to_dtype(dtype)?;
        Ok(m)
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
        // Scale Q (shape [b, h, s, d]) instead of attn_scores ([b, h, s, s]) —
        // mathematically identical and avoids allocating/scanning an extra [b, h, s, s] tensor.
        let q_scaled = q_c.affine(scale, 0.0)?;
        let attn_scores = q_scaled
            .matmul(&kt_c)?
            .to_dtype(candle_core::DType::F32)?;
        let attn_scores = match self.attn_logit_softcapping {
            Some(cap) if cap > 0.0 => attn_scores.affine(1.0 / cap, 0.0)?.tanh()?.affine(cap, 0.0)?,
            _ => attn_scores,
        };
        let mask = match self.sliding_window {
            Some(_) => self.sliding_mask(s, key_len, start_pos, candle_core::DType::F32, attn_scores.device())?,
            None => causal_mask(s, key_len, start_pos, candle_core::DType::F32, attn_scores.device())?,
        };
        let attn_scores = attn_scores.broadcast_add(&mask)?;
        // `softmax_last_dim` has no backward pass in candle, so use `softmax`.
        let attn = candle_nn::ops::softmax(&attn_scores, candle_core::D::Minus1)?
            .to_dtype(orig_dtype)?;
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
    use_swiglu: bool,
}

impl Mlp {
    fn load(cfg: &ModelConfig, vb: candle_nn::VarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let i = cfg.intermediate_size;
        Ok(Self {
            gate_proj: MaybeLoRA::Base(Linear::load(h, i, false, vb.pp("gate_proj"))?),
            up_proj: MaybeLoRA::Base(Linear::load(h, i, false, vb.pp("up_proj"))?),
            down_proj: MaybeLoRA::Base(Linear::load(i, h, false, vb.pp("down_proj"))?),
            use_swiglu: cfg.use_swiglu,
        })
    }

    fn forward(&self, x: &candle_core::Tensor, use_lora: bool) -> Result<candle_core::Tensor> {
        let gate = self.gate_proj.forward_mode(x, use_lora)?;
        let up = self.up_proj.forward_mode(x, use_lora)?;
        let gated = if self.use_swiglu {
            // SwiGLU: silu(gate) * up  (stronger capacity than plain GELU)
            (candle_nn::ops::silu(&gate)? * up)?
        } else {
            // GELU baseline: gelu(gate) * up
            (candle_nn::ops::silu(&gate)? * up)?
        };
        self.down_proj.forward_mode(&gated, use_lora)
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

fn load_norm(cfg: &ModelConfig, vb: candle_nn::VarBuilder) -> Result<RmsNorm> {
    if cfg.model_type.eq_ignore_ascii_case("gemma")
        || cfg.model_type.eq_ignore_ascii_case("gemma2")
    {
        RmsNorm::load_gemma(cfg.hidden_size, cfg.rms_norm_eps, vb)
    } else {
        RmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, vb)
    }
}

impl DecoderLayer {
    fn load(cfg: &ModelConfig, vb: candle_nn::VarBuilder) -> Result<Self> {
        Ok(Self {
            input_norm: load_norm(cfg, vb.pp("input_layernorm"))?,
            attn: Attention::load(cfg, vb.pp("self_attn"))?,
            post_attn_norm: load_norm(cfg, vb.pp("post_attention_layernorm"))?,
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
        let norm = load_norm(&cfg, vb_m.pp("norm"))?;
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
            cfg.rope_scaling.as_ref().and_then(|v| v.as_str()),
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
        let logits = match self.cfg.final_logit_softcapping {
            Some(cap) if cap > 0.0 => logits.affine(1.0 / cap, 0.0)?.tanh()?.affine(cap, 0.0)?,
            _ => logits,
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
        let logits = match self.cfg.final_logit_softcapping {
            Some(cap) if cap > 0.0 => logits.affine(1.0 / cap, 0.0)?.tanh()?.affine(cap, 0.0)?,
            _ => logits,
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
        let logits = match self.cfg.final_logit_softcapping {
            Some(cap) if cap > 0.0 => logits.affine(1.0 / cap, 0.0)?.tanh()?.affine(cap, 0.0)?,
            _ => logits,
        };
        Ok(Tensor::from_candle(logits))
    }

    fn inject_lora(&mut self, targets: &[String], r: usize, alpha: f64, dropout: f64) -> Result<usize> {
        let mut injected = 0;
        for layer in &mut self.layers {
            for (name, proj) in layer.attn.named_projs_mut() {
                if targets.iter().any(|t| t == name) && proj.inject(r, alpha, dropout)? {
                    injected += 1;
                }
            }
            for (name, proj) in layer.mlp.named_projs_mut() {
                if targets.iter().any(|t| t == name) && proj.inject(r, alpha, dropout)? {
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

    fn forward_checkpointed(
        &self,
        input_ids: &Tensor,
    ) -> Result<(Tensor, Vec<candle_core::Tensor>)> {
        let mut x = self.embed_tokens.forward_candle(&input_ids.inner)?;
        let mut detached_inputs = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
        detached_inputs.push(x.clone());
        // Detach right away so each layer's graph is freed.
        x = layer.forward(&x, &self.rope, true)?.detach();
        }
        x = self.norm.forward_candle(&x)?;
        let logits = match &self.lm_head {
            Some(head) => head.forward_candle(&x)?,
            None => x.broadcast_matmul(&self.embed_tokens.weight().t()?)?,
        };
        let logits = match self.cfg.final_logit_softcapping {
            Some(cap) if cap > 0.0 => logits.affine(1.0 / cap, 0.0)?.tanh()?.affine(cap, 0.0)?,
            _ => logits,
        };
        let logits_detached = logits.detach();
        Ok((Tensor::from_candle(logits_detached), detached_inputs))
    }

    fn backward_checkpointed(
        &self,
        detached_inputs: &[candle_core::Tensor],
        dloss_dlogits: &candle_core::Tensor,
    ) -> Result<Vec<Option<candle_core::Tensor>>> {
        let num_layers = self.layers.len();
        if detached_inputs.len() != num_layers {
            return Err(rt_core::RtError::Candle(candle_core::Error::Msg(format!(
                "detached_inputs len {} != num layers {}",
                detached_inputs.len(),
                num_layers
            ))));
        }

        // Precompute position mapping: for each layer, the positions in trainable_vars()
        // occupied by its LoRA variables (in proj order: q,k,v,o,gate,up,down).
        let mut layer_var_positions: Vec<Vec<usize>> = Vec::with_capacity(num_layers);
        let mut pos = 0;
        for layer in &self.layers {
            let mut layer_positions = Vec::new();
            for proj in [
                &layer.attn.q_proj,
                &layer.attn.k_proj,
                &layer.attn.v_proj,
                &layer.attn.o_proj,
                &layer.mlp.gate_proj,
                &layer.mlp.up_proj,
                &layer.mlp.down_proj,
            ] {
                let n = proj.trainable_vars().len();
                for _ in 0..n {
                    layer_positions.push(pos);
                    pos += 1;
                }
            }
            layer_var_positions.push(layer_positions);
        }

        let mut grads = vec![None; pos];

        // dLoss/dLogits must first go back through the final norm and LM head
        // to become the gradient of the last layer's output.
        let last = self.layers.last().zip(detached_inputs.last());
        let Some((layer, input)) = last else {
            return Ok(grads);
        };
        let hidden = Var::from_tensor(&layer.forward(input, &self.rope, true)?.detach())?;
        let normed = self.norm.forward_candle(&hidden)?;
        let logits = match &self.lm_head {
            Some(head) => head.forward_candle(&normed)?,
            None => normed.broadcast_matmul(&self.embed_tokens.weight().t()?)?,
        };
        let logits = match self.cfg.final_logit_softcapping {
            Some(cap) if cap > 0.0 => logits.affine(1.0 / cap, 0.0)?.tanh()?.affine(cap, 0.0)?,
            _ => logits,
        };
        let gs = (logits * dloss_dlogits)?.sum_all()?.backward()?;
        let mut upstream = gs
            .get(&hidden)
            .ok_or_else(|| {
                rt_core::RtError::Candle(candle_core::Error::Msg(
                    "missing hidden state gradient".into(),
                ))
            })?
            .clone();
        for layer_idx in (0..num_layers).rev() {
            let input = detached_inputs[layer_idx].clone();
            let input_var = Var::from_tensor(&input)?;
            let output = self.layers[layer_idx]
                .forward(&input_var, &self.rope, true)?;
            let scaled = output * &upstream;
            let gs = scaled?.sum_all()?.backward()?;

            // Input gradient becomes upstream for the previous layer.
            upstream = gs
                .get(&input_var)
                .ok_or_else(|| {
                    candle_core::Error::Msg(format!(
                        "missing input gradient for layer {layer_idx}"
                    ))
                })?
                .clone();

            // Collect param gradients for this layer's LoRA variables.
            let mut var_idx = 0;
            for proj in [
                &self.layers[layer_idx].attn.q_proj,
                &self.layers[layer_idx].attn.k_proj,
                &self.layers[layer_idx].attn.v_proj,
                &self.layers[layer_idx].attn.o_proj,
                &self.layers[layer_idx].mlp.gate_proj,
                &self.layers[layer_idx].mlp.up_proj,
                &self.layers[layer_idx].mlp.down_proj,
            ] {
                for var in proj.trainable_vars() {
                    let grad = gs
                        .get(&var)
                        .ok_or_else(|| {
                            candle_core::Error::Msg(format!(
                                "missing gradient for layer {layer_idx} var {var_idx} shape {:?}", var.shape()
                            ))
                        })?
                        .clone();
                    let position = layer_var_positions[layer_idx][var_idx];
                    grads[position] = Some(grad);
                    var_idx += 1;
                }
            }
        }

        Ok(grads)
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

    /// Identity-safe layer expansion: append `add_layers` new decoder blocks whose residual
    /// outputs (o_proj and down_proj) are zero-initialized so each new block computes
    /// `x + 0 + 0 = x` at insertion time. Old layers keep their trained weights.
    fn expand_layers(&mut self, add_layers: usize) -> Result<usize> {
        if add_layers == 0 {
            return Ok(self.layers.len());
        }
        let h = self.cfg.hidden_size;
        let i = self.cfg.intermediate_size;
        let head_dim = self.cfg.head_dim();
        let num_heads = self.cfg.num_attention_heads;
        let num_kv_heads = self.cfg.kv_heads();
        let kv_dim = num_kv_heads * head_dim;
        let dev = self.device;
        let candle_dev = dev.to_candle()?;
        let dtype = self.embed_tokens.weight().dtype();
        let _start_idx = self.layers.len();

        for _ in 0..add_layers {
            // Identity-safe: o_proj and down_proj are zero, so the block starts as x -> x.
            // The rest is random so that gradients can reach the zeroed outputs.
            let zeros_hh = candle_core::Tensor::zeros((h, h), dtype, &candle_dev)?;
            let random = |rows: usize, cols: usize| -> Result<candle_core::Tensor> {
                Ok(candle_core::Tensor::randn(0f32, 0.02f32, (rows, cols), &candle_dev)?
                    .to_dtype(dtype)?)
            };
            let bias = |len: usize| -> Result<Option<candle_core::Tensor>> {
                if self.cfg.attention_bias {
                    Ok(Some(candle_core::Tensor::zeros(len, dtype, &candle_dev)?))
                } else {
                    Ok(None)
                }
            };
            let ones_h = candle_core::Tensor::ones(h, dtype, &candle_dev)?;
            let zeros_ih = candle_core::Tensor::zeros((h, i), dtype, &candle_dev)?;

            let attn = Attention {
                q_proj: MaybeLoRA::Base(Linear::new(random(h, h)?, bias(h)?)),
                k_proj: MaybeLoRA::Base(Linear::new(random(kv_dim, h)?, bias(kv_dim)?)),
                v_proj: MaybeLoRA::Base(Linear::new(random(kv_dim, h)?, bias(kv_dim)?)),
                o_proj: MaybeLoRA::Base(Linear::new(zeros_hh, bias(h)?)), // zero-init: identity residual
                num_heads,
                num_kv_heads,
                head_dim,
                sliding_window: self.cfg.sliding_window,
                attn_logit_softcapping: self.cfg.attn_logit_softcapping,
            };
            let mlp = Mlp {
                gate_proj: MaybeLoRA::Base(Linear::new(random(i, h)?, None)),
                up_proj: MaybeLoRA::Base(Linear::new(random(i, h)?, None)),
                down_proj: MaybeLoRA::Base(Linear::new(zeros_ih, None)), // zero-init: identity residual
                use_swiglu: self.cfg.use_swiglu,
            };
            let layer = DecoderLayer {
                input_norm: RmsNorm::new(ones_h.clone(), self.cfg.rms_norm_eps),
                attn,
                post_attn_norm: RmsNorm::new(ones_h.clone(), self.cfg.rms_norm_eps),
                mlp,
            };
            self.layers.push(layer);
        }
        self.cfg.num_hidden_layers += add_layers;
        Ok(self.layers.len())
    }

    /// Merge all LoRA adapters into base weights, then append `add_layers` new identity-safe
    /// decoder blocks. This is how a small model grown on tokens becomes a larger model:
    /// the trained knowledge is merged in, then the model depth increases for further training.
    fn merge_and_grow(&mut self, add_layers: usize) -> Result<usize> {
        self.merge_lora()?;
        let before = self.layers.len();
        self.expand_layers(add_layers)?;
        Ok(self.layers.len() - before)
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
            use_swiglu: true,
            sliding_window: None,
            rope_scaling: None,
            kv_cache_quant: false,
            fp8_enabled: false,
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            hidden_act: None,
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

    #[test]
    fn gradient_checkpointing_matches_normal_path_with_lora() {
        let dev = candle_core::Device::Cpu;
        let cfg = ModelConfig {
            model_type: "custom_lm".to_string(),
            vocab_size: 16,
            hidden_size: 8,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: Some(1),
            intermediate_size: 16,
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

        let mut tensors = HashMap::new();
        let rand = |shape: &[usize]| {
            candle_core::Tensor::randn(0f32, 0.5, shape.to_vec(), &dev).unwrap()
        };
        tensors.insert("model.embed_tokens.weight".to_string(), rand(&[16, 8]));
        tensors.insert("model.norm.weight".to_string(), rand(&[8]));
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
                tensors.insert(format!("model.layers.{i}.{name}.weight"), rand(&shape));
            }
        }
        let vb = candle_nn::VarBuilder::from_tensors(tensors, candle_core::DType::F32, &dev);
        let mut model = GenericCausalLM::load(cfg, vb, DType::F32, Device::Cpu).unwrap();

        // Inject LoRA into every attention projection.
        model
            .inject_lora(&["q_proj", "k_proj", "v_proj", "o_proj"].map(String::from), 2, 4.0, 0.0)
            .unwrap();

        // lora_b starts at zero, which would make every lora_a gradient zero.
        for var in model.trainable_vars() {
            var.set(&candle_core::Tensor::randn(0f32, 0.3, var.shape(), &dev).unwrap())
                .unwrap();
        }

        let input_ids = Tensor::from_u32(vec![3, 9, 1, 14], &[1, 4], Device::Cpu).unwrap();
        let targets = Tensor::from_u32(vec![9, 1, 14, 5], &[4], Device::Cpu).unwrap();

        // ---- Normal path: forward + backward through the full graph ----
        let logits = model.forward(&input_ids).unwrap();
        let loss = Tensor::chunked_cross_entropy(&logits, &targets, 256, 0.1).unwrap();
        let gs = loss.inner.backward().unwrap();
        let trainable = model.trainable_vars();
        let normal_grads: Vec<Option<candle_core::Tensor>> = trainable
            .iter()
            .map(|v| gs.get(v).cloned())
            .collect();

        // ---- Checkpointed path ----
        let (logits_ckpt, detached_inputs) =
            model.forward_checkpointed(&input_ids).unwrap();

        // dLoss/dLogits via a separate Var so loss.backward() stays in a tiny graph.
        let logits_var = Var::from_tensor(&logits_ckpt.inner).unwrap();
        let logits_rt = Tensor::from_candle(candle_core::Tensor::clone(&*logits_var));
        let loss2 = Tensor::chunked_cross_entropy(&logits_rt, &targets, 256, 0.1).unwrap();
        let gs2 = loss2.inner.backward().unwrap();
        let dloss_dlogits = gs2.get(&*logits_var).unwrap().clone();

        // Manual backward through layers in reverse.
        let ckpt_grads = model
            .backward_checkpointed(&detached_inputs, &dloss_dlogits)
            .unwrap();

        // Compare gradient-by-gradient.
        assert_eq!(normal_grads.len(), ckpt_grads.len());
        for (i, (ng, cg)) in normal_grads.iter().zip(ckpt_grads.iter()).enumerate() {
            match (ng, cg) {
                (Some(a), Some(b)) => {
                    let a_vec = a.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                    let b_vec = b.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                    assert_eq!(
                        a_vec.len(),
                        b_vec.len(),
                        "gradient {i} length mismatch"
                    );
                    for (j, (x, y)) in a_vec.iter().zip(b_vec.iter()).enumerate() {
                        assert!(
                            (x - y).abs() <= 1e-4 * (1.0 + x.abs()),
                            "gradient {i}[{j}]: {x} vs {y}"
                        );
                    }
                }
                _ => panic!("gradient {i} is missing"),
            }
        }
    }
}
