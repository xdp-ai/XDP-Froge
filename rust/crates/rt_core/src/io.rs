//! SafeTensors loading and saving helpers.

use crate::{DType, Device, Result, RtError};
use std::collections::HashMap;
use std::path::Path;

/// Load one or more `.safetensors` files from a model directory via memory-mapping.
pub fn load_var_builder(
    model_dir: &Path,
    dtype: DType,
    device: Device,
) -> Result<candle_nn::VarBuilder<'static>> {
    let mut files = Vec::new();
    let single = model_dir.join("model.safetensors");
    if single.exists() {
        files.push(single);
    } else if model_dir.is_dir() {
        for entry in std::fs::read_dir(model_dir)? {
            let p = entry?.path();
            if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                files.push(p);
            }
        }
        files.sort();
    }
    if files.is_empty() {
        return Err(RtError::InvalidArg(format!(
            "no .safetensors files found in {}",
            model_dir.display()
        )));
    }
    let dev = device.to_candle()?;
    match device {
        Device::Cpu => {
            // SAFETY: safetensors files remain immutable while mapped.
            let vb = unsafe {
                candle_nn::VarBuilder::from_mmaped_safetensors(&files, dtype.to_candle(), &dev)?
            };
            Ok(vb)
        }
        Device::Cuda(_) | Device::Metal(_) => {
            // Load on CPU without mmap, then transfer cleanly to GPU to avoid
            // CUDA_ERROR_OPERATING_SYSTEM on newer drivers (e.g. CUDA 13.0 / Colab T4).
            let mut all_tensors = HashMap::new();
            for file in &files {
                let map = candle_core::safetensors::load(file, &candle_core::Device::Cpu)?;
                for (name, t) in map {
                    let t = t.to_dtype(dtype.to_candle())?.to_device(&dev)?;
                    all_tensors.insert(name, t);
                }
            }
            Ok(candle_nn::VarBuilder::from_tensors(
                all_tensors,
                dtype.to_candle(),
                &dev,
            ))
        }
    }
}

/// Save named tensors to a single `.safetensors` file.
pub fn save_safetensors(
    tensors: &HashMap<String, candle_core::Tensor>,
    path: &Path,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    candle_core::safetensors::save(tensors, path)?;
    Ok(())
}
