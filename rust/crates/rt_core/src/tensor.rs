//! Thin, PyTorch-like Tensor wrapper around `candle_core::Tensor`.

use crate::device::{DType, Device};
use crate::Result;
use candle_core::D;
use candle_nn::ops;

#[derive(Clone, Debug)]
pub struct Tensor {
    pub inner: candle_core::Tensor,
}

impl Tensor {
    pub fn from_candle(inner: candle_core::Tensor) -> Self {
        Self { inner }
    }

    pub fn zeros(shape: &[usize], dtype: DType, device: Device) -> Result<Self> {
        let dev = device.to_candle()?;
        Ok(Self::from_candle(candle_core::Tensor::zeros(
            shape,
            dtype.to_candle(),
            &dev,
        )?))
    }

    pub fn ones(shape: &[usize], dtype: DType, device: Device) -> Result<Self> {
        let dev = device.to_candle()?;
        Ok(Self::from_candle(candle_core::Tensor::ones(
            shape,
            dtype.to_candle(),
            &dev,
        )?))
    }

    pub fn randn(shape: &[usize], mean: f32, std: f32, device: Device) -> Result<Self> {
        let dev = device.to_candle()?;
        Ok(Self::from_candle(candle_core::Tensor::randn(
            mean, std, shape, &dev,
        )?))
    }

    pub fn from_f32(data: Vec<f32>, shape: &[usize], device: Device) -> Result<Self> {
        let dev = device.to_candle()?;
        Ok(Self::from_candle(candle_core::Tensor::from_vec(
            data, shape, &dev,
        )?))
    }

    pub fn from_u32(data: Vec<u32>, shape: &[usize], device: Device) -> Result<Self> {
        let dev = device.to_candle()?;
        Ok(Self::from_candle(candle_core::Tensor::from_vec(
            data, shape, &dev,
        )?))
    }

    pub fn shape(&self) -> Vec<usize> {
        self.inner.dims().to_vec()
    }

    pub fn dtype(&self) -> DType {
        DType::from_candle(self.inner.dtype())
    }

    pub fn to_dtype(&self, dtype: DType) -> Result<Self> {
        Ok(Self::from_candle(self.inner.to_dtype(dtype.to_candle())?))
    }

    pub fn to_device(&self, device: Device) -> Result<Self> {
        Ok(Self::from_candle(self.inner.to_device(&device.to_candle()?)?))
    }

    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        Ok(Self::from_candle(self.inner.reshape(shape)?))
    }

    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self> {
        Ok(Self::from_candle(self.inner.transpose(dim0, dim1)?))
    }

    pub fn add(&self, rhs: &Self) -> Result<Self> {
        Ok(Self::from_candle(self.inner.broadcast_add(&rhs.inner)?))
    }

    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        Ok(Self::from_candle(self.inner.broadcast_sub(&rhs.inner)?))
    }

    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        Ok(Self::from_candle(self.inner.broadcast_mul(&rhs.inner)?))
    }

    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        Ok(Self::from_candle(self.inner.matmul(&rhs.inner)?))
    }

    pub fn silu(&self) -> Result<Self> {
        Ok(Self::from_candle(candle_nn::ops::silu(&self.inner)?))
    }

    pub fn gelu(&self) -> Result<Self> {
        Ok(Self::from_candle(self.inner.gelu()?))
    }

    pub fn softmax_last_dim(&self) -> Result<Self> {
        Ok(Self::from_candle(candle_nn::ops::softmax(
            &self.inner,
            candle_core::D::Minus1,
        )?))
    }

    pub fn mean_all(&self) -> Result<Self> {
        Ok(Self::from_candle(self.inner.mean_all()?))
    }

    pub fn sum_all(&self) -> Result<Self> {
        Ok(Self::from_candle(self.inner.sum_all()?))
    }

    pub fn cat(tensors: &[&Self], dim: usize) -> Result<Self> {
        let refs: Vec<&candle_core::Tensor> = tensors.iter().map(|t| &t.inner).collect();
        Ok(Self::from_candle(candle_core::Tensor::cat(&refs, dim)?))
    }

    pub fn cross_entropy(logits: &Self, targets: &Self) -> Result<Self> {
        Self::cross_entropy_smooth(logits, targets, 0.0)
    }

    /// Memory-saving chunked cross-entropy over the sequence/batch dimension.
    /// Splits flattened `[N, vocab]` logits into slices of `chunk_size` rows.
    /// If `label_smoothing > 0`, applies label smoothing: (1-eps)*NLL + eps*mean_log_probs.
    pub fn chunked_cross_entropy(
        logits: &Self,
        targets: &Self,
        chunk_size: usize,
        label_smoothing: f64,
    ) -> Result<Self> {
        let (n, vocab) = if logits.inner.rank() == 3 {
            let (b, s, v) = logits.inner.dims3()?;
            (b * s, v)
        } else {
            logits.inner.dims2()?
        };
        let cs = chunk_size.max(1);
        let eps = label_smoothing.clamp(0.0, 1.0);
        let flat_l = logits.inner.reshape((n, vocab))?;
        let flat_t = targets.inner.reshape((n,))?;
        let mut weighted_sum: Option<candle_core::Tensor> = None;
        let mut start = 0;
        while start < n {
            let len = (n - start).min(cs);
            let lc = flat_l.narrow(0, start, len)?.to_dtype(candle_core::DType::F32)?;
            let tc = flat_t.narrow(0, start, len)?;
            let chunk_loss = Self::cross_entropy_smooth(
                &Self::from_candle(lc),
                &Self::from_candle(tc),
                eps,
            )?;
            // Stay in tensor ops so gradients can flow back to the logits.
            let part = chunk_loss.inner.affine(len as f64 / n as f64, 0.0)?;
            weighted_sum = Some(match weighted_sum {
                Some(sum) => sum.add(&part)?,
                None => part,
            });
            start += len;
        }
        match weighted_sum {
            Some(loss) => Ok(Self::from_candle(loss)),
            None => Ok(Self::from_candle(candle_core::Tensor::new(0f32, flat_l.device())?)),
        }
    }

    /// Cross-entropy with optional label smoothing.
    pub fn cross_entropy_smooth(logits: &Self, targets: &Self, eps: f64) -> Result<Self> {
        let l = logits.inner.to_dtype(candle_core::DType::F32)?;
        let log_probs = ops::log_softmax(&l, candle_core::D::Minus1)?;
        let dims = l.dims2()?;
        let (rows, _vocab) = (dims.0, dims.1);
        // NLL: -log_probs[target]; gather needs indices of shape [rows, 1].
        let targets_inner = targets
            .inner
            .to_dtype(candle_core::DType::I64)?
            .reshape((rows, 1))?;
        let nll = log_probs.gather(&targets_inner, 1)?.mean_all()?.neg()?;
        // Smooth term: mean of all log_probs (encourages uniform distribution)
        let smooth = log_probs.mean_all()?.neg()?;
        let loss = (nll.affine(1.0 - eps, 0.0)? + smooth.affine(eps, 0.0)?)?;
        Ok(Self::from_candle(loss))
    }

    pub fn item_f32(&self) -> Result<f32> {
        Ok(self.inner.to_dtype(candle_core::DType::F32)?.to_scalar::<f32>()?)
    }

    pub fn to_vec_f32(&self) -> Result<Vec<f32>> {
        Ok(self
            .inner
            .flatten_all()?
            .to_dtype(candle_core::DType::F32)?
            .to_vec1::<f32>()?)
    }

    pub fn mean_keepdim_last(&self) -> Result<Self> {
        Ok(Self::from_candle(self.inner.mean_keepdim(D::Minus1)?))
    }
}
