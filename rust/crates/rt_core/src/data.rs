//! Zero-padding packed token shard reader (`u32_le` `.bin`) in pure Rust.

use crate::{Result, RtError};
use std::fs::File;
use std::io::Read;
use std::path::Path;

pub struct PackedShard {
    pub tokens: Vec<u32>,
    pub seq_len: usize,
    pub num_sequences: usize,
}

impl PackedShard {
    pub fn from_bin(path: &Path, seq_len: usize) -> Result<Self> {
        if seq_len == 0 {
            return Err(RtError::InvalidArg("seq_len must be > 0".to_string()));
        }
        let mut f = File::open(path)?;
        let mut bytes = Vec::new();
        f.read_to_end(&mut bytes)?;
        if bytes.len() % 4 != 0 {
            return Err(RtError::InvalidArg(format!(
                "shard {} byte length is not a multiple of 4",
                path.display()
            )));
        }
        let tokens: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let stride = seq_len + 1;
        let num_sequences = tokens.len() / stride;
        if num_sequences == 0 {
            return Err(RtError::InvalidArg(format!(
                "shard {} too short: {} tokens < required {}",
                path.display(),
                tokens.len(),
                stride
            )));
        }
        Ok(Self {
            tokens,
            seq_len,
            num_sequences,
        })
    }

    /// Removes exact duplicate token sequences using FNV-1a 64-bit hashing (zero extra deps).
    /// Returns `(unique_sequences, removed_count)`.
    pub fn dedup_sequences(&mut self) -> (usize, usize) {
        use std::collections::HashSet;
        let stride = self.seq_len + 1;
        let mut seen = HashSet::with_capacity(self.num_sequences);
        let mut kept = Vec::with_capacity(self.tokens.len());
        let mut unique = 0usize;
        let mut removed = 0usize;

        for i in 0..self.num_sequences {
            let start = i * stride;
            let seq = &self.tokens[start..start + stride];
            let mut h: u64 = 0xcbf29ce484222325;
            for &tok in seq {
                h ^= tok as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            if seen.insert(h) {
                kept.extend_from_slice(seq);
                unique += 1;
            } else {
                removed += 1;
            }
        }
        self.tokens = kept;
        self.num_sequences = unique;
        (unique, removed)
    }

    /// Returns packed `(input_ids, targets)` for sequence index `idx` (wraps around modulo `num_sequences`).
    pub fn get_sequence(&self, idx: usize) -> (Vec<u32>, Vec<u32>) {
        let i = idx % self.num_sequences;
        let start = i * (self.seq_len + 1);
        let slice = &self.tokens[start..start + self.seq_len + 1];
        (slice[..self.seq_len].to_vec(), slice[1..].to_vec())
    }

    /// Returns flattened `(input_ids, targets)` for a batch of sequence indices
    /// with layout `[indices.len(), seq_len]`.
    pub fn get_batch(&self, indices: &[usize]) -> (Vec<u32>, Vec<u32>) {
        let total = indices.len() * self.seq_len;
        let mut xs = Vec::with_capacity(total);
        let mut ys = Vec::with_capacity(total);
        for &idx in indices {
            let i = idx % self.num_sequences;
            let start = i * (self.seq_len + 1);
            let slice = &self.tokens[start..start + self.seq_len + 1];
            xs.extend_from_slice(&slice[..self.seq_len]);
            ys.extend_from_slice(&slice[1..]);
        }
        (xs, ys)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_batch_packs_multiple_sequences_in_order() {
        let shard = PackedShard {
            tokens: vec![1, 2, 3, 4, 10, 20, 30, 40],
            seq_len: 3,
            num_sequences: 2,
        };
        let (xs, ys) = shard.get_batch(&[0, 1]);
        assert_eq!(xs, vec![1, 2, 3, 10, 20, 30]);
        assert_eq!(ys, vec![2, 3, 4, 20, 30, 40]);
    }
}
