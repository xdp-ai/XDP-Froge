//! Device and DType abstractions over `candle_core`.

use crate::{Result, RtError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Cuda(usize),
    Metal(usize),
}

impl Device {
    pub fn parse(s: &str) -> Result<Self> {
        let lower = s.trim().to_ascii_lowercase();
        if lower == "cpu" {
            return Ok(Self::Cpu);
        }
        if lower == "cuda" || lower == "gpu" {
            return Ok(Self::Cuda(0));
        }
        if let Some(rest) = lower.strip_prefix("cuda:") {
            let idx = rest
                .parse::<usize>()
                .map_err(|_| RtError::InvalidArg(format!("invalid cuda device index: {s}")))?;
            return Ok(Self::Cuda(idx));
        }
        if lower == "metal" || lower == "mps" {
            return Ok(Self::Metal(0));
        }
        if let Some(rest) = lower.strip_prefix("metal:") {
            let idx = rest
                .parse::<usize>()
                .map_err(|_| RtError::InvalidArg(format!("invalid metal device index: {s}")))?;
            return Ok(Self::Metal(idx));
        }
        Err(RtError::InvalidArg(format!("unknown device: {s}")))
    }

    pub fn to_candle(&self) -> Result<candle_core::Device> {
        match *self {
            Self::Cpu => Ok(candle_core::Device::Cpu),
            Self::Cuda(idx) => candle_core::Device::new_cuda(idx).map_err(|e| {
                RtError::InvalidArg(format!(
                    "failed to initialize cuda:{idx} ({e}). \
                     If running on Colab with CUDA 13.0 / Driver 580, ensure PyTorch did not \
                     lock a conflicting CUDA runtime before loading mymodel, or restart the \
                     runtime and run mymodel._C.Model.load(...) directly."
                ))
            }),
            Self::Metal(idx) => Ok(candle_core::Device::new_metal(idx)?),
        }
    }

    pub fn name(&self) -> String {
        match *self {
            Self::Cpu => "cpu".to_string(),
            Self::Cuda(idx) => format!("cuda:{idx}"),
            Self::Metal(idx) => format!("metal:{idx}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    I64,
    U32,
}

impl DType {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" | "float32" => Ok(Self::F32),
            "f16" | "fp16" | "float16" => Ok(Self::F16),
            "bf16" | "bfloat16" => Ok(Self::BF16),
            "i64" | "int64" => Ok(Self::I64),
            "u32" | "uint32" => Ok(Self::U32),
            other => Err(RtError::InvalidArg(format!("unknown dtype: {other}"))),
        }
    }

    pub fn to_candle(&self) -> candle_core::DType {
        match *self {
            Self::F32 => candle_core::DType::F32,
            Self::F16 => candle_core::DType::F16,
            Self::BF16 => candle_core::DType::BF16,
            Self::I64 => candle_core::DType::I64,
            Self::U32 => candle_core::DType::U32,
        }
    }

    pub fn from_candle(dt: candle_core::DType) -> Self {
        match dt {
            candle_core::DType::F16 => Self::F16,
            candle_core::DType::BF16 => Self::BF16,
            candle_core::DType::I64 => Self::I64,
            candle_core::DType::U32 => Self::U32,
            _ => Self::F32,
        }
    }

    pub fn name(&self) -> &'static str {
        match *self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::I64 => "i64",
            Self::U32 => "u32",
        }
    }
}
