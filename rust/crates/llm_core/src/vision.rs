//! Vision bridge (stage A). Frozen encoder features, computed once by
//! python/extract_vision_features.py, are read here and mapped into Qwen's embedding space
//! by a small trainable projector. Nothing in this module decodes images.
//!
//! * `f16_bits_to_f32` and `load_features` need no crate and are always compiled.
//! * `Projector` needs candle and is compiled only with `--features vision`.

use std::fs::File;
use std::io::Read;
use std::path::Path;

/// Converts an IEEE-754 half-precision bit pattern to f32. Handles zero, subnormals, inf and NaN.
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // Subnormal: value = frac * 2^-24. Shift until the leading bit reaches position 10.
            let mut e: i32 = 113; // biased exponent of 2^-14
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            (sign << 31) | ((e as u32) << 23) | ((f & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Reads a `[rows, dim]` little-endian f16 feature file into f32. Rejects any size mismatch.
pub fn load_features(path: &Path, dim: usize) -> Result<Vec<f32>, String> {
    if dim == 0 {
        return Err("feature dim must be > 0".into());
    }
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|mut f| f.read_to_end(&mut bytes))
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if bytes.len() % 2 != 0 {
        return Err(format!("{}: odd byte count, not f16 data", path.display()));
    }
    let values = bytes.len() / 2;
    if values % dim != 0 {
        return Err(format!("{}: {values} values is not a multiple of dim {dim}", path.display()));
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect())
}

#[cfg(feature = "candle")]
pub mod projector {
    use candle_core::{Result, Tensor};
    use candle_nn::{linear, Linear, Module, VarBuilder};

    /// Maps one image vector `[B, vision_dim]` to `[B, 1, text_dim]`: one "image token" for Qwen.
    /// A single Linear keeps the trainable part small (about 0.7M parameters for 768 -> 896).
    pub struct Projector {
        lin: Linear,
    }

    impl Projector {
        pub fn new(vision_dim: usize, text_dim: usize, vb: VarBuilder) -> Result<Self> {
            Ok(Self { lin: linear(vision_dim, text_dim, vb.pp("vision_proj"))? })
        }

        pub fn forward(&self, feats: &Tensor) -> Result<Tensor> {
            self.lin.forward(feats)?.unsqueeze(1)
        }
    }
}

/// Stage A2: trains ONLY the projector. Qwen and its LoRA stay frozen (LoRA is identity: `lora_b` = 0
/// and its variables are never given to the optimizer).
///
/// Each example is `[image token] ++ caption tokens`. The loss is next-token cross-entropy on the
/// caption tokens only; the image position predicts the first caption token.
#[cfg(feature = "candle")]
pub mod train {
    use super::projector::Projector;
    use crate::qwen::{QwenConfig, QwenForCausalLM};
    use candle_core::{DType, Device, Tensor};
    use candle_nn::{loss::cross_entropy, AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
    use std::fs::{self, OpenOptions};
    use std::io::Write;
    use std::path::PathBuf;

    pub struct VisionTrainConfig {
        pub model_dir: PathBuf,
        /// Row-major `[rows, dim]` features (f32, already decoded from f16).
        pub features: Vec<f32>,
        pub dim: usize,
        /// Caption token ids, one vector per row, EOS included.
        pub captions: Vec<Vec<u32>>,
        pub out_dir: PathBuf,
        pub steps: usize,
        pub lr: f64,
        /// Fraction of rows held out for validation (the last rows, deterministic).
        pub val_fraction: f64,
        pub cuda: bool,
        pub log_every: usize,
    }

    fn device(cuda: bool) -> Result<Device, String> {
        if cuda {
            #[cfg(feature = "cuda")]
            {
                return Device::new_cuda(0).map_err(|e| format!("cuda init failed: {e}"));
            }
            #[cfg(not(feature = "cuda"))]
            {
                return Err("cuda requested but built without `--features cuda`".into());
            }
        }
        Ok(Device::Cpu)
    }

    fn row_loss(
        model: &QwenForCausalLM,
        proj: &Projector,
        feats: &[f32],
        dim: usize,
        row: usize,
        caption: &[u32],
        dev: &Device,
    ) -> Result<Tensor, String> {
        let e = |err: candle_core::Error| format!("{err}");
        let n = caption.len();
        if n < 2 {
            return Err(format!("caption row {row} has fewer than 2 tokens"));
        }
        let f = Tensor::from_slice(&feats[row * dim..(row + 1) * dim], (1, dim), dev).map_err(e)?;
        let img = proj.forward(&f).map_err(e)?; // (1, 1, H)
        let ids = Tensor::from_slice(caption, (1, n), dev).map_err(e)?;
        let txt = model.embed(&ids).map_err(e)?; // (1, n, H)
        let x = Tensor::cat(&[&img, &txt], 1).map_err(e)?; // (1, n+1, H)
        let logits = model.forward_embeds(&x).map_err(e)?; // (1, n+1, V)
        let vocab = logits.dim(2).map_err(e)?;
        let pred = logits.narrow(1, 0, n).map_err(e)?.reshape((n, vocab)).map_err(e)?;
        let pred = pred.to_dtype(DType::F32).map_err(e)?;
        let tgt = Tensor::from_slice(caption, (n,), dev).map_err(e)?;
        cross_entropy(&pred, &tgt).map_err(e)
    }

    fn jnum(v: f64) -> String {
        if v.is_finite() { format!("{v:.8}") } else { "null".to_string() }
    }

    pub fn train_projector(cfg: &VisionTrainConfig) -> Result<(), String> {
        let rows = cfg.captions.len();
        if rows < 2 {
            return Err("need at least 2 image-caption pairs".into());
        }
        if cfg.features.len() != rows * cfg.dim {
            return Err(format!("{} feature values != {rows} rows x dim {}", cfg.features.len(), cfg.dim));
        }
        let n_val = ((rows as f64 * cfg.val_fraction).round() as usize).clamp(1, rows - 1);
        let n_train = rows - n_val;

        let dev = device(cfg.cuda)?;
        let dtype = DType::F32;
        let qcfg = QwenConfig::qwen2_5_0_5b();
        let base_st = cfg.model_dir.join("model.safetensors");
        let base_vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[base_st], dtype, &dev)
                .map_err(|e| format!("load base weights: {e}"))?
        };
        // LoRA exists only to satisfy the model structure. It is identity (lora_b = 0) and is never optimised.
        let lora_map = VarMap::new();
        let lora_vb = VarBuilder::from_varmap(&lora_map, dtype, &dev);
        let model = QwenForCausalLM::load(&qcfg, 16, 32.0, base_vb, lora_vb, dtype, &dev)
            .map_err(|e| format!("load Qwen: {e}"))?;

        let pmap = VarMap::new();
        let pvb = VarBuilder::from_varmap(&pmap, dtype, &dev);
        let proj = Projector::new(cfg.dim, qcfg.hidden_size, pvb).map_err(|e| format!("projector: {e}"))?;
        let mut opt = AdamW::new(
            pmap.all_vars(),
            ParamsAdamW { lr: cfg.lr, weight_decay: 0.0, ..Default::default() },
        )
        .map_err(|e| format!("optimizer: {e}"))?;

        fs::create_dir_all(&cfg.out_dir).map_err(|e| format!("create {}: {e}", cfg.out_dir.display()))?;
        let mut tel = OpenOptions::new()
            .create(true)
            .append(true)
            .open(cfg.out_dir.join("telemetry.jsonl"))
            .map_err(|e| format!("telemetry: {e}"))?;
        let dev_name = if cfg.cuda { "cuda:0" } else { "cpu" };

        let eval = |n: usize| -> Result<Option<f64>, String> {
            let mut sum = 0f64;
            let mut count = 0usize;
            for row in n_train..(n_train + n.min(n_val)) {
                let l = row_loss(&model, &proj, &cfg.features, cfg.dim, row, &cfg.captions[row], &dev)?
                    .to_scalar::<f32>()
                    .map_err(|e| format!("{e}"))? as f64;
                if !l.is_finite() {
                    return Ok(None);
                }
                sum += l;
                count += 1;
            }
            Ok(if count == 0 { None } else { Some(sum / count as f64) })
        };

        for step in 0..cfg.steps {
            let row = step % n_train;
            let loss = row_loss(&model, &proj, &cfg.features, cfg.dim, row, &cfg.captions[row], &dev)?;
            let lv = loss.to_scalar::<f32>().map_err(|e| format!("{e}"))? as f64;
            if !lv.is_finite() {
                return Err(format!("non-finite loss at step {step}; projector not saved"));
            }
            opt.backward_step(&loss).map_err(|e| format!("backward: {e}"))?;

            if (step + 1) % cfg.log_every.max(1) == 0 || step + 1 == cfg.steps {
                let val = eval(64)?;
                let line = format!(
                    "{{\"type\":\"vision_step\",\"step\":{},\"train_loss\":{},\"val_loss\":{},\"lr\":{},\"dtype\":\"f32\",\"device\":\"{dev_name}\",\"rows_train\":{n_train},\"rows_val\":{n_val}}}\n",
                    step + 1,
                    jnum(lv),
                    val.map(jnum).unwrap_or_else(|| "null".into()),
                    jnum(cfg.lr),
                );
                tel.write_all(line.as_bytes()).map_err(|e| format!("telemetry write: {e}"))?;
                xdp_logging::print!("{line}");
            }
        }

        pmap.save(cfg.out_dir.join("projector.safetensors")).map_err(|e| format!("save projector: {e}"))?;
        let manifest = format!(
            "{{\"schema\":\"mymodel.projector.v1\",\"vision_dim\":{},\"text_dim\":{},\"steps\":{},\"rows\":{rows}}}\n",
            cfg.dim, qcfg.hidden_size, cfg.steps
        );
        fs::write(cfg.out_dir.join("projector_manifest.json"), manifest).map_err(|e| format!("manifest: {e}"))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_known_values() {
        assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
        assert_eq!(f16_bits_to_f32(0xC000), -2.0);
        assert_eq!(f16_bits_to_f32(0x3800), 0.5);
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
        assert!(f16_bits_to_f32(0x7C00).is_infinite());
        assert!(f16_bits_to_f32(0x7E00).is_nan());
    }

    #[test]
    fn f16_subnormals() {
        // smallest subnormal = 2^-24, largest subnormal = (1023/1024) * 2^-14
        assert_eq!(f16_bits_to_f32(0x0001), 2f32.powi(-24));
        let largest = f16_bits_to_f32(0x03FF);
        assert!((largest - (1023.0 / 1024.0) * 2f32.powi(-14)).abs() < 1e-12);
    }
}
