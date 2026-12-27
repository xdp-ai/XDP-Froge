//! `BrainFilterStack`: a trainable block injected between frozen Qwen decoder layers.
//!
//! Only compiled with `--features brain_stack`. The default and CUDA builds do not include it.
//!
//! out = x + sigmoid(forget) * W_up( silu( W_down(x) ) )
//!
//! * Residual path: `x` passes through unchanged, so gradients reach every earlier layer
//!   without vanishing through the block.
//! * Forget gate: one value per hidden dimension, initialised to `sigmoid(3) ~= 0.95`,
//!   so the current representation is kept by default and the model learns to reduce it.
//! * Zero-init: `W_up` starts at exactly zero, so the block is the identity at step 0 and
//!   the base model's outputs are not disturbed. `W_down` keeps a random init, otherwise
//!   zeroing both would block the gradient from reaching either one.

use candle_core::{Result, Tensor};
use candle_nn::{ops, Init, Linear, Module, VarBuilder};

pub struct BrainFilterStack {
    down: Linear,
    up: Linear,
    forget: Tensor,
}

impl BrainFilterStack {
    /// `vb` should be a prefix that is unique per block, e.g. `vb.pp(format!("stack{i}"))`.
    pub fn new(hidden: usize, bottleneck: usize, vb: VarBuilder) -> Result<Self> {
        let w_down = vb.pp("down").get_with_hints(
            (bottleneck, hidden),
            "weight",
            Init::Randn { mean: 0.0, stdev: 0.02 },
        )?;
        let w_up = vb.pp("up").get_with_hints((hidden, bottleneck), "weight", Init::Const(0.0))?;
        let forget = vb.get_with_hints((hidden,), "forget", Init::Const(3.0))?;
        Ok(Self {
            down: Linear::new(w_down, None),
            up: Linear::new(w_up, None),
            forget,
        })
    }

    /// `x`: `(batch, seq, hidden)`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.down.forward(x)?.silu()?;
        let f = self.up.forward(&h)?;
        let gate = ops::sigmoid(&self.forget)?;
        let gated = f.broadcast_mul(&gate)?;
        x + &gated
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use candle_nn::VarMap;

    #[test]
    fn identity_at_init() -> Result<()> {
        let dev = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let block = BrainFilterStack::new(16, 4, vb.pp("stack0"))?;
        let x = Tensor::randn(0f32, 1f32, (2, 3, 16), &dev)?;
        let y = block.forward(&x)?;
        let diff = (&y - &x)?.abs()?.sum_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-6, "block must be the identity at init, diff={diff}");
        Ok(())
    }

    #[test]
    fn gradients_reach_the_block() -> Result<()> {
        let dev = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let block = BrainFilterStack::new(16, 4, vb.pp("stack0"))?;
        let x = Tensor::randn(0f32, 1f32, (2, 3, 16), &dev)?;
        // Use a non-trivial target so the loss has a nonzero gradient at init.
        let target = Tensor::randn(0f32, 1f32, (2, 3, 16), &dev)?;
        let loss = (block.forward(&x)? - &target)?.sqr()?.sum_all()?;
        let grads = loss.backward()?;
        let up = varmap.data().lock().unwrap().get("stack0.up.weight").cloned()
            .expect("up.weight registered");
        assert!(grads.get(up.as_tensor()).is_some(), "W_up must receive a gradient");
        Ok(())
    }
}
