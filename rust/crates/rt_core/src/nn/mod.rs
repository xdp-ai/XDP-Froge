//! Neural network building blocks (`Module`, `Linear`, `Embedding`, `RmsNorm`, `RoPE`, `LoRALinear`).

pub mod linear;
pub mod lora;
pub mod norm;
pub mod rope;

pub use linear::{Embedding, Linear};
pub use lora::LoRALinear;
pub use norm::{LayerNorm, RmsNorm};
pub use rope::RotaryEmbedding;

use crate::{Result, Tensor};

/// Core trait implemented by all composable layers in `rt_core`.
pub trait Module: Send {
    fn forward(&self, x: &Tensor) -> Result<Tensor>;
}
