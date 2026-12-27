//! Modality-keyed replay bank for the Qwen LoRA trainer.
//!
//! One file per modality: `<dir>/<modality>.bin` = u32 LE header `[rows, width]` followed by
//! `rows * width` token ids. A row is a whole window of `width = seq_len + 1` tokens, so
//! `x = w[..seq_len]` and `y = w[1..]` need no re-tokenisation.
//!
//! * `absorb_once` writes a modality's bank once, from its own training stream (reservoir sample).
//!   If the file already exists (resume), it is loaded and nothing is re-sampled.
//! * `mix` replaces rows of the current batch with windows from OTHER modalities, each row with
//!   probability `ratio`, deterministically from the step number.
//! * The batcher offset is never touched, so checkpoint save/resume behaves as before.
//!
//! Replay only has material once another modality has written its bank.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub struct ReplayBank {
    dir: PathBuf,
    width: usize,
    cap: usize,
    banks: BTreeMap<String, Vec<Vec<u32>>>,
}

fn splitmix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn write_bank(path: &Path, width: usize, rows: &[Vec<u32>]) -> Result<(), String> {
    let mut buf = Vec::with_capacity(8 + rows.len() * width * 4);
    buf.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(width as u32).to_le_bytes());
    for r in rows {
        for t in r {
            buf.extend_from_slice(&t.to_le_bytes());
        }
    }
    let tmp = path.with_extension("bin.tmp");
    fs::write(&tmp, &buf).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))
}

fn read_bank(path: &Path, width: usize) -> Result<Vec<Vec<u32>>, String> {
    let b = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if b.len() < 8 {
        return Err(format!("{}: truncated replay header", path.display()));
    }
    let rows = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
    let w = u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as usize;
    if w != width {
        return Err(format!("{}: window {w} != expected {width} (seq_len changed?)", path.display()));
    }
    if b.len() != 8 + rows * w * 4 {
        return Err(format!("{}: size mismatch, file is damaged", path.display()));
    }
    Ok(b[8..]
        .chunks_exact(w * 4)
        .map(|c| c.chunks_exact(4).map(|t| u32::from_le_bytes([t[0], t[1], t[2], t[3]])).collect())
        .collect())
}

impl ReplayBank {
    /// Loads every `<modality>.bin` from `own_dir`, then from each extra dir. `own_dir` wins on a clash.
    pub fn open(own_dir: &Path, extra_dirs: &[PathBuf], width: usize, cap: usize) -> Result<Self, String> {
        fs::create_dir_all(own_dir).map_err(|e| format!("create replay dir {}: {e}", own_dir.display()))?;
        let mut bank = Self { dir: own_dir.to_path_buf(), width, cap, banks: BTreeMap::new() };
        let dirs = std::iter::once(own_dir.to_path_buf()).chain(extra_dirs.iter().cloned());
        for d in dirs {
            if !d.is_dir() {
                continue;
            }
            for ent in fs::read_dir(&d).map_err(|e| format!("read {}: {e}", d.display()))? {
                let p = ent.map_err(|e| e.to_string())?.path();
                if p.extension().map_or(false, |e| e == "bin") {
                    let key = p.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                    if key.is_empty() || bank.banks.contains_key(&key) {
                        continue;
                    }
                    let rows = read_bank(&p, width)?;
                    bank.banks.insert(key, rows);
                }
            }
        }
        Ok(bank)
    }

    /// Writes this modality's bank once. An existing bank (from an earlier run or resume) is kept as is.
    pub fn absorb_once(&mut self, modality: &str, tokens: &[u32], seed: u64) -> Result<(), String> {
        if self.banks.contains_key(modality) {
            return Ok(());
        }
        let w = self.width;
        let mut kept: Vec<Vec<u32>> = Vec::with_capacity(self.cap);
        for i in 0..tokens.len() / w {
            let win = tokens[i * w..(i + 1) * w].to_vec();
            if kept.len() < self.cap {
                kept.push(win);
            } else {
                let j = (splitmix(seed ^ i as u64) % (i as u64 + 1)) as usize;
                if j < self.cap {
                    kept[j] = win;
                }
            }
        }
        write_bank(&self.dir.join(format!("{modality}.bin")), w, &kept)?;
        self.banks.insert(modality.to_string(), kept);
        Ok(())
    }

    /// Replaces rows of the batch with windows from other modalities. Row r is replaced with
    /// probability `ratio`; the source modality rotates, so one large bank cannot crowd out the rest.
    pub fn mix(&self, step: u64, current: &str, x: &mut [u32], y: &mut [u32], batch: usize, seq_len: usize, ratio: f64) {
        if ratio <= 0.0 {
            return;
        }
        let banks: Vec<&Vec<Vec<u32>>> = self
            .banks
            .iter()
            .filter(|(k, v)| k.as_str() != current && !v.is_empty())
            .map(|(_, v)| v)
            .collect();
        if banks.is_empty() {
            return;
        }
        for r in 0..batch {
            let h = splitmix(step.wrapping_mul(0x0000_0100_0000_01B3).wrapping_add(r as u64));
            let u = (h >> 11) as f64 / (1u64 << 53) as f64;
            if u >= ratio {
                continue;
            }
            let bank = banks[(h as usize) % banks.len()];
            let win = &bank[(splitmix(h) as usize) % bank.len()];
            x[r * seq_len..(r + 1) * seq_len].copy_from_slice(&win[..seq_len]);
            y[r * seq_len..(r + 1) * seq_len].copy_from_slice(&win[1..]);
        }
    }

    pub fn modalities(&self) -> Vec<String> {
        self.banks.keys().cloned().collect()
    }
}
