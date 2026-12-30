//! `rt_core`: General-purpose tensor, neural network, LoRA, optimizer, and I/O runtime
//! backed by `candle` (CPU / CUDA / Metal).

pub mod cluster;
pub mod complex;
pub mod data;
pub mod quant;
pub mod device;
pub mod io;
pub mod nn;
pub mod optim;
pub mod rl;
pub mod tensor;
pub mod vision;

pub use cluster::{detect_gpus, AutoPlan, GpuInfo};
pub use data::PackedShard;
pub use device::{DType, Device};
pub use tensor::Tensor;

#[derive(thiserror::Error, Debug)]
pub enum RtError {
    #[error("candle error: {0}")]
    Candle(#[from] candle_core::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid argument: {0}")]
    InvalidArg(String),
    #[error("not supported: {0}")]
    NotSupported(String),
}

pub type Result<T> = std::result::Result<T, RtError>;
