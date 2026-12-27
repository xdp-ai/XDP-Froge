//! `Linear` and `Embedding` layers.

use super::Module;
use crate::{Result, Tensor};
use candle_nn::Module as _;

pub struct Linear {
    pub weight: candle_core::Tensor,
    pub bias: Option<candle_core::Tensor>,
}

impl Linear {
    pub fn new(weight: candle_core::Tensor, bias: Option<candle_core::Tensor>) -> Self {
        Self { weight, bias }
    }

    pub fn load(
        in_features: usize,
        out_features: usize,
        with_bias: bool,
        vb: candle_nn::VarBuilder,
    ) -> Result<Self> {
        let weight = vb.get((out_features, in_features), "weight")?;
        let bias = if with_bias {
            Some(vb.get(out_features, "bias")?)
        } else {
            None
        };
        Ok(Self { weight, bias })
    }

    pub fn forward_candle(&self, x: &candle_core::Tensor) -> Result<candle_core::Tensor> {
        let w = self.weight.t()?;
        let y = x.broadcast_matmul(&w)?;
        match &self.bias {
            Some(b) => Ok(y.broadcast_add(b)?),
            None => Ok(y),
        }
    }
}

impl Module for Linear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(Tensor::from_candle(self.forward_candle(&x.inner)?))
    }
}

pub struct Embedding {
    inner: candle_nn::Embedding,
}

impl Embedding {
    pub fn load(vocab_size: usize, hidden_size: usize, vb: candle_nn::VarBuilder) -> Result<Self> {
        let inner = candle_nn::embedding(vocab_size, hidden_size, vb)?;
        Ok(Self { inner })
    }

    pub fn weight(&self) -> &candle_core::Tensor {
        self.inner.embeddings()
    }

    pub fn forward_candle(&self, ids: &candle_core::Tensor) -> Result<candle_core::Tensor> {
        Ok(self.inner.forward(ids)?)
    }
}

impl Module for Embedding {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(Tensor::from_candle(self.forward_candle(&x.inner)?))
    }
}
