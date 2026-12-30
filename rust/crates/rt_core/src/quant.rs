//! NF4 4-bit quantization building blocks for QLoRA.
//!
//! Stores 4-bit NormalFloat indices packed two per byte alongside per-block
//! F32 scaling factors so large base weights can reside in ~4x less VRAM and
//! be dequantized on the fly during forward/backward passes.

/// Standard 16-level NF4 codebook (Dettmers et al., QLoRA).
pub const NF4_CODEBOOK: [f32; 16] = [
    -1.0,
    -0.6961928,
    -0.52507305,
    -0.3949175,
    -0.28444138,
    -0.18477343,
    -0.09105004,
    0.0,
    0.0795803,
    0.1609302,
    0.2461123,
    0.33791524,
    0.44070983,
    0.562617,
    0.72295684,
    1.0,
];

/// Precomputed midpoints between adjacent `NF4_CODEBOOK` entries for fast quantization.
const NF4_MIDPOINTS: [f32; 15] = [
    -0.8480964,
    -0.6106329,
    -0.45999527,
    -0.33967945,
    -0.2346074,
    -0.13791174,
    -0.04552502,
    0.03979015,
    0.12025525,
    0.20352125,
    0.29201376,
    0.38931254,
    0.50166345,
    0.6427869,
    0.86147845,
];

/// Quantize a normalized scalar in `[-1, 1]` to a 4-bit NF4 index (`0..=15`).
/// Tie-breaking: `norm > m` maps exact midpoint values to the **lower** index.
#[inline]
fn quantize_nf4_scalar(norm: f32) -> u8 {
    NF4_MIDPOINTS.partition_point(|&m| norm > m) as u8
}

/// Quantized linear weight tensor using blockwise NF4.
#[derive(Clone, Debug)]
pub struct Nf4Weight {
    /// Two 4-bit NF4 indices packed per byte (low nibble = even, high nibble = odd).
    packed: Vec<u8>,
    /// Absmax scale factor per block.
    scales: Vec<f32>,
    /// Number of elements per quantization block (always >= 2).
    block_size: usize,
    /// Original element count (before even padding).
    len: usize,
}

impl Nf4Weight {
    /// Construct an `Nf4Weight` from raw parts with full invariant validation.
    pub fn from_parts(
        packed: Vec<u8>,
        scales: Vec<f32>,
        block_size: usize,
        len: usize,
    ) -> Result<Self, String> {
        if block_size < 2 {
            return Err(format!("NF4 block_size must be >= 2, got {block_size}"));
        }
        let expected_blocks = Self::expected_num_blocks(len, block_size);
        if scales.len() != expected_blocks {
            return Err(format!(
                "NF4 scales len mismatch: expected {expected_blocks}, got {}",
                scales.len()
            ));
        }
        if scales.iter().any(|&s| !s.is_finite() || s <= 0.0) {
            return Err("NF4 scales must all be finite and > 0.0".to_string());
        }
        let expected_bytes = Self::expected_packed_len(len, block_size);
        if packed.len() != expected_bytes {
            return Err(format!(
                "NF4 packed len mismatch: expected {expected_bytes}, got {}",
                packed.len()
            ));
        }
        Ok(Self {
            packed,
            scales,
            block_size,
            len,
        })
    }

    fn expected_num_blocks(len: usize, block_size: usize) -> usize {
        if len == 0 {
            0
        } else {
            (len + block_size - 1) / block_size
        }
    }

    fn expected_packed_len(len: usize, block_size: usize) -> usize {
        let mut bytes = 0usize;
        let mut remaining = len;
        while remaining > 0 {
            let b = remaining.min(block_size);
            bytes += (b + 1) / 2;
            remaining -= b;
        }
        bytes
    }

    pub fn packed(&self) -> &[u8] {
        &self.packed
    }

    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Quantize an F32 slice into blockwise NF4.
    /// Returns an error if `block_size < 2`.
    pub fn quantize_f32(data: &[f32], block_size: usize) -> Result<Self, String> {
        if block_size < 2 {
            return Err(format!("NF4 block_size must be >= 2, got {block_size}"));
        }
        if data.iter().any(|&x| !x.is_finite()) {
            return Err("NF4 input contains NaN or Inf".to_string());
        }
        let num_blocks = Self::expected_num_blocks(data.len(), block_size);
        let mut scales = Vec::with_capacity(num_blocks);
        let mut packed = Vec::with_capacity(Self::expected_packed_len(data.len(), block_size));

        for chunk in data.chunks(block_size) {
            let absmax = chunk.iter().fold(0.0f32, |acc, &x| acc.max(x.abs()));
            let scale = if absmax == 0.0 { 1.0 } else { absmax };
            let inv_scale = 1.0 / scale;
            scales.push(scale);

            let mut iter = chunk.iter();
            while let Some(&a) = iter.next() {
                let lo = quantize_nf4_scalar((a * inv_scale).clamp(-1.0, 1.0));
                let hi = match iter.next() {
                    Some(&b) => quantize_nf4_scalar((b * inv_scale).clamp(-1.0, 1.0)),
                    None => 0,
                };
                packed.push(lo | (hi << 4));
            }
        }

        Self::from_parts(packed, scales, block_size, data.len())
    }

    /// Dequantize back to F32 using blockwise iteration with bounds checking.
    pub fn dequantize_f32(&self) -> Result<Vec<f32>, String> {
        let expected_bytes = Self::expected_packed_len(self.len, self.block_size);
        if self.packed.len() < expected_bytes {
            return Err(format!(
                "NF4 packed buffer too short: expected at least {expected_bytes}, got {}",
                self.packed.len()
            ));
        }
        let mut out = Vec::with_capacity(self.len);
        let mut byte_idx = 0usize;
        let mut remaining = self.len;

        for &scale in &self.scales {
            let block_len = remaining.min(self.block_size);
            let pairs = block_len / 2;
            for _ in 0..pairs {
                let byte = self.packed[byte_idx];
                byte_idx += 1;
                out.push(NF4_CODEBOOK[(byte & 0x0F) as usize] * scale);
                out.push(NF4_CODEBOOK[((byte >> 4) & 0x0F) as usize] * scale);
            }
            if block_len % 2 == 1 {
                let byte = self.packed[byte_idx];
                byte_idx += 1;
                out.push(NF4_CODEBOOK[(byte & 0x0F) as usize] * scale);
            }
            remaining -= block_len;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nf4_codebook_exact_roundtrip() {
        let absmax = 3.5f32;
        let data: Vec<f32> = NF4_CODEBOOK.iter().map(|&c| c * absmax).collect();
        let q = Nf4Weight::quantize_f32(&data, 16).unwrap();
        assert_eq!(q.packed().len(), 8);
        assert_eq!(q.scales().len(), 1);
        let deq = q.dequantize_f32().unwrap();
        assert_eq!(deq.len(), data.len());
        for (orig, rec) in data.iter().zip(deq.iter()) {
            assert!((orig - rec).abs() < 1e-6, "orig={orig} rec={rec}");
        }
    }

    #[test]
    fn nf4_midpoint_tie_breaks_to_lower_index() {
        for (i, &m) in NF4_MIDPOINTS.iter().enumerate() {
            let computed = (NF4_CODEBOOK[i] + NF4_CODEBOOK[i + 1]) * 0.5;
            assert!((m - computed).abs() < 1e-6, "midpoint {i}: stored={m} computed={computed}");
            assert_eq!(quantize_nf4_scalar(m), i as u8, "midpoint {i} tie-break");
        }
    }

    #[test]
    fn nf4_handles_empty_input() {
        let q = Nf4Weight::quantize_f32(&[], 64).unwrap();
        assert!(q.is_empty());
        assert_eq!(q.packed().len(), 0);
        assert_eq!(q.scales().len(), 0);
        assert_eq!(q.dequantize_f32().unwrap(), Vec::<f32>::new());
    }

    #[test]
    fn nf4_rejects_invalid_block_size_and_corrupt_parts() {
        assert!(Nf4Weight::quantize_f32(&[0.0, 1.0], 0).is_err());
        assert!(Nf4Weight::quantize_f32(&[0.0, 1.0], 1).is_err());
        assert!(Nf4Weight::from_parts(vec![0], vec![1.0], 4, 4).is_err());
        assert!(Nf4Weight::from_parts(vec![0, 0], vec![1.0, 1.0], 4, 4).is_err());
        assert!(Nf4Weight::from_parts(vec![0, 0], vec![1.0], 4, 4).is_ok());
    }

    #[test]
    fn nf4_handles_odd_length_blocks_accurately() {
        let data = vec![-1.0, -0.52507305, 0.0, 0.562617, 1.0];
        let q = Nf4Weight::quantize_f32(&data, 3).unwrap();
        let deq = q.dequantize_f32().unwrap();
        assert_eq!(deq.len(), 5);
        for (orig, rec) in data.iter().zip(deq.iter()) {
            assert!((orig - rec).abs() < 1e-5, "orig={orig} rec={rec}");
        }
    }
}
