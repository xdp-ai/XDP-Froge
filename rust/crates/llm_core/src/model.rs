//! Day 1 & Day 2: 10M decoder-only Transformer implemented with `candle`.
//!
//! Strictly follows `ModelSpec::spec_10m()` (no stacking / no expansion above 10M).
//! Target dtype on Tesla T4 (SM 7.5): `DType::F16` weights/activations, `DType::F32`
//! cross-entropy loss for numerical stability.

#[cfg(feature = "candle")]
use crate::ModelSpec;
#[cfg(feature = "candle")]
use candle_core::{DType, Device, IndexOp, Result, Tensor, D};
#[cfg(feature = "candle")]
use candle_nn::{embedding, linear_no_bias, Embedding, Linear, Module, VarBuilder};

#[cfg(feature = "candle")]
pub struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

#[cfg(feature = "candle")]
impl RmsNorm {
    pub fn load(size: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let weight = vb.get_with_hints(size, "weight", candle_nn::Init::Const(1.0))?;
        Ok(Self { weight, eps })
    }
}

#[cfg(feature = "candle")]
impl Module for RmsNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dtype = x.dtype();
        let x_f32 = x.to_dtype(DType::F32)?;
        let variance = x_f32.sqr()?.mean_keepdim(D::Minus1)?;
        let x_norm = x_f32.broadcast_div(&(variance + self.eps)?.sqrt()?)?;
        let out = x_norm.to_dtype(dtype)?.broadcast_mul(&self.weight)?;
        Ok(out)
    }
}

#[cfg(feature = "candle")]
pub struct RotaryEmbedding {
    cos: Tensor,
    sin: Tensor,
}

#[cfg(feature = "candle")]
impl RotaryEmbedding {
    pub fn new(head_dim: usize, max_seq_len: usize, theta: f64, dtype: DType, dev: &Device) -> Result<Self> {
        let inv_freq: Vec<f32> = (0..head_dim)
            .step_by(2)
            .map(|i| 1f32 / (theta.powf(i as f64 / head_dim as f64) as f32))
            .collect();
        let inv_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_len), dev)?.to_dtype(DType::F32)?;
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        let cos = freqs.cos()?.to_dtype(dtype)?;
        let sin = freqs.sin()?.to_dtype(dtype)?;
        Ok(Self { cos, sin })
    }

    pub fn apply(&self, x: &Tensor, seq_len: usize) -> Result<Tensor> {
        // x: [B, H, T, D]
        let cos = self.cos.i(..seq_len)?.unsqueeze(0)?.unsqueeze(0)?;
        let sin = self.sin.i(..seq_len)?.unsqueeze(0)?.unsqueeze(0)?;
        let half = x.dim(D::Minus1)? / 2;
        let x1 = x.narrow(D::Minus1, 0, half)?;
        let x2 = x.narrow(D::Minus1, half, half)?;
        let y1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
        let y2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;
        Tensor::cat(&[y1, y2], D::Minus1)
    }
}

#[cfg(feature = "candle")]
pub struct CausalSelfAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    num_heads: usize,
    head_dim: usize,
}

#[cfg(feature = "candle")]
impl CausalSelfAttention {
    pub fn load(spec: &ModelSpec, vb: VarBuilder) -> Result<Self> {
        let h = spec.hidden_size;
        Ok(Self {
            q_proj: linear_no_bias(h, h, vb.pp("q_proj"))?,
            k_proj: linear_no_bias(h, h, vb.pp("k_proj"))?,
            v_proj: linear_no_bias(h, h, vb.pp("v_proj"))?,
            o_proj: linear_no_bias(h, h, vb.pp("o_proj"))?,
            num_heads: spec.num_heads,
            head_dim: h / spec.num_heads,
        })
    }

    pub fn forward(&self, x: &Tensor, rope: &RotaryEmbedding, mask: &Tensor) -> Result<Tensor> {
        let (b, t, h) = x.dims3()?;
        let q = self
            .q_proj
            .forward(x)?
            .reshape((b, t, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape((b, t, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, t, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;

        let q = rope.apply(&q, t)?;
        let k = rope.apply(&k, t)?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let attn = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
        let attn = attn.broadcast_add(mask)?;
        let attn = candle_nn::ops::softmax(&attn, candle_core::D::Minus1)?;
        let out = attn.matmul(&v)?.transpose(1, 2)?.reshape((b, t, h))?;
        self.o_proj.forward(&out)
    }
}

#[cfg(feature = "candle")]
pub struct SwiGluMlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

#[cfg(feature = "candle")]
impl SwiGluMlp {
    pub fn load(spec: &ModelSpec, vb: VarBuilder) -> Result<Self> {
        let h = spec.hidden_size;
        let i = spec.intermediate_size;
        Ok(Self {
            gate_proj: linear_no_bias(h, i, vb.pp("gate_proj"))?,
            up_proj: linear_no_bias(h, i, vb.pp("up_proj"))?,
            down_proj: linear_no_bias(i, h, vb.pp("down_proj"))?,
        })
    }
}

#[cfg(feature = "candle")]
impl Module for SwiGluMlp {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = candle_nn::ops::silu(&self.gate_proj.forward(x)?)?;
        let up = self.up_proj.forward(x)?;
        self.down_proj.forward(&(gate * up)?)
    }
}

#[cfg(feature = "candle")]
pub struct TransformerBlock {
    input_layernorm: RmsNorm,
    self_attn: CausalSelfAttention,
    post_attention_layernorm: RmsNorm,
    mlp: SwiGluMlp,
}

#[cfg(feature = "candle")]
impl TransformerBlock {
    pub fn load(spec: &ModelSpec, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            input_layernorm: RmsNorm::load(spec.hidden_size, 1e-5, vb.pp("input_layernorm"))?,
            self_attn: CausalSelfAttention::load(spec, vb.pp("self_attn"))?,
            post_attention_layernorm: RmsNorm::load(
                spec.hidden_size,
                1e-5,
                vb.pp("post_attention_layernorm"),
            )?,
            mlp: SwiGluMlp::load(spec, vb.pp("mlp"))?,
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

/// Phase 0–2 baseline 10M decoder-only Transformer.
/// Tensor names match `ModelSpec::expected_tensor_names()` (`model.embed_tokens.weight`, etc.).
#[cfg(feature = "candle")]
pub struct Transformer10M {
    pub spec: ModelSpec,
    embed_tokens: Embedding,
    layers: Vec<TransformerBlock>,
    norm: RmsNorm,
    rope: RotaryEmbedding,
}

#[cfg(feature = "candle")]
impl Transformer10M {
    pub fn load(spec: ModelSpec, vb: VarBuilder, dtype: DType, dev: &Device) -> Result<Self> {
        let m = vb.pp("model");
        let embed_tokens = embedding(spec.vocab_size, spec.hidden_size, m.pp("embed_tokens"))?;
        let mut layers = Vec::with_capacity(spec.num_layers);
        for i in 0..spec.num_layers {
            layers.push(TransformerBlock::load(&spec, m.pp(format!("layers.{i}")))?);
        }
        let norm = RmsNorm::load(spec.hidden_size, 1e-5, m.pp("norm"))?;
        let head_dim = spec.hidden_size / spec.num_heads;
        let rope = RotaryEmbedding::new(head_dim, spec.max_seq_len, 10000.0, dtype, dev)?;
        Ok(Self {
            spec,
            embed_tokens,
            layers,
            norm,
            rope,
        })
    }

    fn causal_mask(seq_len: usize, dtype: DType, dev: &Device) -> Result<Tensor> {
        let mask: Vec<f32> = (0..seq_len)
            .flat_map(|i| {
                (0..seq_len).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 })
            })
            .collect();
        Tensor::from_vec(mask, (1, 1, seq_len, seq_len), dev)?.to_dtype(dtype)
    }

    /// Forward pass returning logits `[B, T, vocab_size]` using tied word embeddings.
    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let (_b, t) = input_ids.dims2()?;
        let mut x = self.embed_tokens.forward(input_ids)?;
        let mask = Self::causal_mask(t, x.dtype(), x.device())?;
        for layer in &self.layers {
            x = layer.forward(&x, &self.rope, &mask)?;
        }
        let x = self.norm.forward(&x)?;
        // Tied lm_head: x @ embed_tokens.weight^T
        let w_t = self.embed_tokens.embeddings().t()?;
        x.matmul(&w_t)
    }
}

/// Cross-entropy loss computed in `F32` for numerical stability under FP16 training.
#[cfg(feature = "candle")]
pub fn cross_entropy_loss_f32(logits: &Tensor, targets: &Tensor) -> Result<Tensor> {
    let (b, t, v) = logits.dims3()?;
    let logits_f32 = logits.to_dtype(DType::F32)?.reshape((b * t, v))?;
    let targets_flat = targets.reshape((b * t,))?;
    candle_nn::loss::cross_entropy(&logits_f32, &targets_flat)
}
