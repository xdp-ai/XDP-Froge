//! Gradient checkpointing prototype for candle-core 0.11.1.
//!
//! Forward keeps only the detached input of each segment. Backward walks the
//! segments in reverse, recomputes one at a time with its input as a `Var`,
//! and backpropagates `sum(output * upstream_grad)`.

use candle_core::{backprop::GradStore, Device, Error, Result, Tensor, Var};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

/// Counts live and peak heap bytes so both paths can be compared on CPU.
struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let live = LIVE.fetch_add(layout.size(), SeqCst) + layout.size();
        PEAK.fetch_max(live, SeqCst);
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), SeqCst);
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

const LAYERS: usize = 64;
const WIDTH: usize = 128;
const BATCH: usize = 256;

struct Layer {
    w: Var,
    b: Var,
}

impl Layer {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.matmul(&self.w.as_tensor().t()?)?;
        candle_nn::ops::silu(&y.broadcast_add(self.b.as_tensor())?)
    }
}

/// Flattened gradient of `var`; a missing gradient is an error.
fn grad(gs: &GradStore, var: &Var) -> Result<Vec<f32>> {
    gs.get(var)
        .ok_or_else(|| Error::Msg("missing gradient in GradStore".into()))?
        .flatten_all()?
        .to_vec1()
}

fn normal(layers: &[Layer], x: &Tensor) -> Result<Vec<Vec<f32>>> {
    let mut h = x.clone();
    for layer in layers {
        h = layer.forward(&h)?;
    }
    let gs = h.sum_all()?.backward()?;
    let mut out = Vec::new();
    for layer in layers {
        out.push(grad(&gs, &layer.w)?);
        out.push(grad(&gs, &layer.b)?);
    }
    Ok(out)
}

fn checkpointed(layers: &[Layer], x: &Tensor) -> Result<Vec<Vec<f32>>> {
    let mut inputs = Vec::with_capacity(layers.len());
    let mut h = x.clone();
    for layer in layers {
        let next = layer.forward(&h)?.detach();
        inputs.push(h);
        h = next;
    }

    // loss = sum(output), so the gradient of the last output is all ones.
    let mut upstream = h.ones_like()?;
    let mut out = Vec::new();
    for layer in layers.iter().rev() {
        let input = inputs.pop().expect("one input per layer");
        let input = Var::from_tensor(&input)?;
        let output = layer.forward(input.as_tensor())?;
        let gs = (output * &upstream)?.sum_all()?.backward()?;
        upstream = gs
            .get(&input)
            .ok_or_else(|| Error::Msg("missing segment input gradient".into()))?
            .clone();
        // Reverse order here; flipped back below.
        out.push(grad(&gs, &layer.b)?);
        out.push(grad(&gs, &layer.w)?);
    }
    out.reverse();
    Ok(out)
}

/// Runs `f` and returns its result with the peak extra heap bytes it used.
fn measured<T>(f: impl FnOnce() -> Result<T>) -> Result<(T, usize)> {
    let start = LIVE.load(SeqCst);
    PEAK.store(start, SeqCst);
    let out = f()?;
    Ok((out, PEAK.load(SeqCst) - start))
}

fn main() -> Result<()> {
    let dev = Device::Cpu;
    let layers = (0..LAYERS)
        .map(|_| {
            let std = 1.0 / (WIDTH as f32).sqrt();
            Ok(Layer {
                w: Var::randn(0f32, std, (WIDTH, WIDTH), &dev)?,
                b: Var::randn(0f32, std, WIDTH, &dev)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let x = Tensor::randn(0f32, 1.0, (BATCH, WIDTH), &dev)?;

    let (expected, normal_peak) = measured(|| normal(&layers, &x))?;
    let (actual, ckpt_peak) = measured(|| checkpointed(&layers, &x))?;

    if expected.len() != actual.len() {
        return Err(Error::Msg("gradient count differs".into()));
    }
    let mut worst = 0f32;
    for (i, (a, b)) in expected.iter().zip(&actual).enumerate() {
        if a.len() != b.len() || a.iter().all(|v| *v == 0.0) {
            return Err(Error::Msg(format!("gradient {i}: bad length or all zero")));
        }
        for (p, q) in a.iter().zip(b) {
            let diff = (p - q).abs() / (1.0 + p.abs());
            // `!(..)` also rejects NaN.
            if !(diff <= 1e-4) {
                return Err(Error::Msg(format!("gradient {i} differs: {p} vs {q}")));
            }
            worst = worst.max(diff);
        }
    }

    println!("{} gradients match, max relative difference {worst:e}", expected.len());
    println!("peak heap, normal:       {:.2} MiB", normal_peak as f64 / 1048576.0);
    println!("peak heap, checkpointed: {:.2} MiB", ckpt_peak as f64 / 1048576.0);
    if ckpt_peak >= normal_peak {
        return Err(Error::Msg("checkpointing did not lower peak memory".into()));
    }
    Ok(())
}
