use brain::Bloom;
use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::Read;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Modality { Text, Photo, Video, ThreeD, Audio, Mixed }

impl Modality {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "text" => Modality::Text,
            "photo" => Modality::Photo,
            "video" => Modality::Video,
            "3d" => Modality::ThreeD,
            "audio" => Modality::Audio,
            "mixed" => Modality::Mixed,
            _ => return None,
        })
    }

    /// Meta slots per row: single modalities use 3; mixed uses a modality id plus 3.
    pub fn meta_len(self) -> usize {
        if self == Modality::Mixed { 4 } else { 3 }
    }

    fn from_id(id: f32) -> Option<Self> {
        match id as i32 {
            0 => Some(Modality::Text),
            1 => Some(Modality::Photo),
            2 => Some(Modality::Video),
            3 => Some(Modality::ThreeD),
            4 => Some(Modality::Audio),
            _ => None,
        }
    }
}

/// Modality sanity checks on the three meta slots:
/// text: utf8_ok, entropy_bits | photo: width, height, corrupt | video: fps, duration_s, frame_drop
/// 3d: vertices, faces, nan_flag | audio: sample_rate, duration_s, clipped_ratio
pub fn check_meta(m: Modality, meta: &[f32]) -> Result<(), &'static str> {
    match m {
        Modality::Text => {
            if meta[0] < 0.5 {
                Err("text_utf8")
            } else if !(1.0..=6.0).contains(&meta[1]) {
                Err("text_entropy")
            } else {
                Ok(())
            }
        }
        Modality::Photo => {
            let (w, h, c) = (meta[0], meta[1], meta[2]);
            if !(16.0..=16384.0).contains(&w) || !(16.0..=16384.0).contains(&h) {
                Err("photo_dims")
            } else if !(0.125..=8.0).contains(&(w / h)) {
                Err("photo_aspect")
            } else if c > 0.5 {
                Err("photo_corrupt")
            } else {
                Ok(())
            }
        }
        Modality::Video => {
            if !(1.0..=240.0).contains(&meta[0]) {
                Err("video_fps")
            } else if !(meta[1] > 0.0 && meta[1] <= 36000.0) {
                Err("video_duration")
            } else if !(0.0..=0.2).contains(&meta[2]) {
                Err("video_frame_drop")
            } else {
                Ok(())
            }
        }
        Modality::ThreeD => {
            let (v, f) = (meta[0], meta[1]);
            if !(4.0..=5e6).contains(&v) || !(1.0..=1e7).contains(&f) || f > 4.0 * v {
                Err("mesh_counts")
            } else if meta[2] > 0.5 {
                Err("mesh_nan")
            } else {
                Ok(())
            }
        }
        Modality::Audio => {
            if !(4000.0..=192000.0).contains(&meta[0]) {
                Err("audio_rate")
            } else if !(meta[1] > 0.0) {
                Err("audio_duration")
            } else if !(0.0..=0.05).contains(&meta[2]) {
                Err("audio_clipped")
            } else {
                Ok(())
            }
        }
        Modality::Mixed => Err("mixed_unreachable"),
    }
}

#[derive(PartialEq)]
pub enum ImageFormat { Png, Jpeg, WebP, Bmp, Unknown }

/// Detect image format from magic bytes.
pub fn detect_image_format(data: &[u8]) -> ImageFormat {
    if data.len() < 12 { return ImageFormat::Unknown; }
    if &data[0..8] == b"\x89PNG\r\n\x1a\n" { return ImageFormat::Png; }
    if &data[0..2] == b"\xff\xd8" { return ImageFormat::Jpeg; }
    if &data[0..4] == b"RIFF" && &data[8..12] == b"WEBP" { return ImageFormat::WebP; }
    if &data[0..2] == b"BM" { return ImageFormat::Bmp; }
    ImageFormat::Unknown
}

/// Extract (width, height) from image header without decoding pixel data.
pub fn image_dimensions(data: &[u8]) -> Option<(u32, u32)> {
    match detect_image_format(data) {
        ImageFormat::Png => {
            // PNG: 8-byte signature, then IHDR chunk: length(4) + "IHDR"(4) + width(4) + height(4)
            if data.len() < 24 { return None; }
            if &data[12..16] != b"IHDR" { return None; }
            let w = u32::from_be_bytes([data[16], data[17], data[18], data[19]]);
            let h = u32::from_be_bytes([data[20], data[21], data[22], data[23]]);
            if w == 0 || h == 0 { return None; }
            Some((w, h))
        }
        ImageFormat::Jpeg => {
            // JPEG: scan for SOF markers (0xFFC0-0xFFCF except 0xFFC4,0xFFD8-0xFFD9)
            let mut i = 2usize;
            while i + 3 < data.len() {
                if data[i] == 0xFF && (0xC0..=0xCF).contains(&data[i + 1]) && data[i + 1] != 0xC4 && data[i + 1] != 0xC8 && data[i + 1] != 0xCC {
                    // SOF marker: length(2) + precision(1) + height(2) + width(2)
                    if i + 8 >= data.len() { return None; }
                    let h = u16::from_be_bytes([data[i + 5], data[i + 6]]) as u32;
                    let w = u16::from_be_bytes([data[i + 7], data[i + 8]]) as u32;
                    if w == 0 || h == 0 { return None; }
                    return Some((w, h));
                }
                // Skip marker + length
                if data[i] == 0xFF && i + 3 < data.len() && data[i + 1] != 0x00 {
                    let seg_len = u16::from_be_bytes([data[i + 2], data[i + 3]]) as usize;
                    i += 2 + seg_len;
                } else {
                    i += 1;
                }
            }
            None
        }
        ImageFormat::WebP => {
            // WebP: RIFF + WEBP + VP8/VP8L/VP8X chunk
            if data.len() < 21 { return None; }
            if &data[12..16] == b"VP8 " {
                // VP8: width at offset 26-27 (14 bits), height at 28-29 (14 bits)
                if data.len() < 30 { return None; }
                let w = ((u16::from_le_bytes([data[24], data[25]]) & 0x3FFF) | ((u16::from_le_bytes([data[26], data[27]]) & 0x3000) >> 2)) as u32;
                let h = ((u16::from_le_bytes([data[26], data[27]]) & 0x0FFF) | ((u16::from_le_bytes([data[28], data[29]]) & 0xC000) >> 2)) as u32;
                if w == 0 || h == 0 { return None; }
                Some((w, h))
            } else if &data[12..16] == b"VP8L" {
                if data.len() < 22 { return None; }
                let w = ((u32::from_le_bytes([data[21], data[22], data[23], 0]) & 0x3FFFFFFF) as u32) + 1;
                let h = (((u32::from_le_bytes([data[23], data[24], data[25], 0]) >> 2) & 0x3FFFFFFF) as u32) + 1;
                if w == 0 || h == 0 { return None; }
                Some((w, h))
            } else if &data[12..16] == b"VP8X" {
                if data.len() < 30 { return None; }
                let w = u32::from_le_bytes([data[24], data[25], data[26], 0]) & 0x00FFFFFF;
                let h = u32::from_le_bytes([data[27], data[28], data[29], 0]) & 0x00FFFFFF;
                if w == 0 || h == 0 { return None; }
                Some((w, h))
            } else {
                None
            }
        }
        ImageFormat::Bmp => {
            // BMP: width(4) at offset 18, height(4) at offset 22 (little-endian)
            if data.len() < 26 { return None; }
            let w = u32::from_le_bytes([data[18], data[19], data[20], data[21]]);
            let h = u32::from_le_bytes([data[22], data[23], data[24], data[25]]);
            if w == 0 || h == 0 { return None; }
            Some((w, h))
        }
        ImageFormat::Unknown => None,
    }
}

/// Validate an image file by reading its header only (bounded RAM, no pixel decode).
pub fn validate_image_file(path: &str) -> Result<(ImageFormat, u32, u32), &'static str> {
    let f = File::open(path).map_err(|_| "cannot_open")?;
    let mut header = Vec::new();
    // up to 1 MB: JPEG stores its size after the metadata segments
    f.take(1 << 20).read_to_end(&mut header).map_err(|_| "cannot_read_header")?;
    let fmt = detect_image_format(&header);
    if fmt == ImageFormat::Unknown { return Err("unknown_image_format"); }
    let (w, h) = image_dimensions(&header).ok_or("cannot_parse_dimensions")?;
    Ok((fmt, w, h))
}

/// 4x4 mean-brightness grid of an uncompressed 24-bit BMP (std only).
fn bmp_grid(path: &str) -> Option<Vec<f32>> {
    let mut d = Vec::new();
    File::open(path).ok()?.take(4 << 20).read_to_end(&mut d).ok()?;
    if d.len() < 54 || &d[0..2] != b"BM" { return None; }
    let le = |i: usize| u32::from_le_bytes([d[i], d[i + 1], d[i + 2], d[i + 3]]) as usize;
    let (off, w, h) = (le(10), le(18), le(22));
    if d[28] != 24 || le(30) != 0 || w == 0 || h == 0 || w > 4096 || h > 4096 { return None; }
    let row = (w * 3 + 3) / 4 * 4;
    if off.checked_add(row * h)? > d.len() { return None; }
    let (mut sum, mut n) = ([0f32; 16], [0f32; 16]);
    for y in 0..h {
        for x in 0..w {
            let p = off + (h - 1 - y) * row + x * 3; // rows are stored bottom-up
            let luma = 0.114 * d[p] as f32 + 0.587 * d[p + 1] as f32 + 0.299 * d[p + 2] as f32;
            let cell = (y * 4 / h) * 4 + x * 4 / w;
            sum[cell] += luma / 255.0;
            n[cell] += 1.0;
        }
    }
    Some((0..16).map(|i| sum[i] / n[i].max(1.0)).collect())
}

pub struct Cfg {
    pub modality: Modality,
    pub dim: usize,
    pub contam: HashSet<u64>,
}

pub enum Outcome {
    Keep(Vec<f32>),
    Drop(&'static str),
}

/// Parses "m1,m2,m3|y,x1..xD" and applies per-row validity and modality checks.
pub fn parse_line(line: &str, cfg: &Cfg) -> Outcome {
    let Some((m, r)) = line.split_once('|') else { return Outcome::Drop("parse") };
    let meta: Vec<f32> = match m.split(',').map(|v| v.trim().parse::<f32>()).collect() {
        Ok(v) => v,
        Err(_) => return Outcome::Drop("parse"),
    };
    let feats: Vec<f32> = match r.split(',').map(|v| v.trim().parse::<f32>()).collect() {
        Ok(v) => v,
        Err(_) => return Outcome::Drop("parse"),
    };
    let ml = cfg.modality.meta_len();
    if meta.len() != ml || feats.len() != cfg.dim + 1 {
        return Outcome::Drop("parse");
    }
    if feats.iter().any(|v| !v.is_finite()) {
        return Outcome::Drop("nonfinite");
    }
    if feats.iter().any(|v| v.abs() > 1e4) {
        return Outcome::Drop("out_of_range");
    }
    let res = if cfg.modality == Modality::Mixed {
        match Modality::from_id(meta[0]) {
            Some(sub) if (meta[0] - meta[0].round()).abs() < 1e-6 => check_meta(sub, &meta[1..4]),
            _ => Err("modality_id"),
        }
    } else {
        check_meta(cfg.modality, &meta)
    };
    match res {
        Ok(()) => Outcome::Keep(feats),
        Err(reason) => Outcome::Drop(reason),
    }
}

/// Feature key used for contamination (train/val leakage) and near-duplicate detection.
pub fn feature_key(x: &[f32]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for v in x {
        ((v * 64.0).round() as i64).hash(&mut h);
    }
    h.finish()
}

#[derive(Default)]
pub struct Stats {
    pub docs_in: u64,
    pub docs_out: u64,
    pub reasons: BTreeMap<&'static str, u64>,
}

/// Sequential stage: contamination filter, then constant-RAM Bloom near-dup rejection.
pub struct Sink {
    bloom: Bloom,
    pub stats: Stats,
}

impl Sink {
    pub fn new() -> Self {
        Self::with_capacity(1 << 20)
    }

    /// Dedupe filter sized for about `expected_docs` unique documents.
    pub fn with_capacity(expected_docs: usize) -> Self {
        Self { bloom: Bloom::with_capacity(expected_docs), stats: Stats::default() }
    }

    /// Bloom saturation metrics as JSON fragment fields (no surrounding braces).
    pub fn bloom_json(&self) -> String {
        format!(
            "\"bloom_fill_ratio\":{:.4},\"bloom_est_fpr\":{:.6}",
            self.bloom.fill_ratio(),
            self.bloom.estimated_fpr()
        )
    }

    /// True when the dedupe filter is too full to trust its rejections.
    pub fn bloom_saturated(&self) -> bool {
        self.bloom.estimated_fpr() > 0.01
    }

    pub fn accept(&mut self, out: Outcome, cfg: &Cfg) -> Option<Vec<f32>> {
        self.stats.docs_in += 1;
        let drop = |s: &mut Self, r: &'static str| {
            *s.stats.reasons.entry(r).or_insert(0) += 1;
            None
        };
        match out {
            Outcome::Drop(r) => drop(self, r),
            Outcome::Keep(feats) => {
                let key = feature_key(&feats[1..]);
                if cfg.contam.contains(&key) {
                    return drop(self, "contaminated");
                }
                if self.bloom.insert(key) {
                    return drop(self, "duplicate");
                }
                self.stats.docs_out += 1;
                Some(feats)
            }
        }
    }
}

impl Default for Sink {
    fn default() -> Self {
        Self::new()
    }
}

pub fn fmt_row(feats: &[f32]) -> String {
    feats.iter().map(|v| format!("{v}")).collect::<Vec<_>>().join(",")
}

/// Parses a chunk on scoped worker threads; results keep input order.
pub fn parse_chunk(lines: &[String], cfg: &Cfg, threads: usize) -> Vec<Outcome> {
    let threads = threads.max(1);
    let per = lines.len().div_ceil(threads).max(1);
    std::thread::scope(|s| {
        let handles: Vec<_> = lines
            .chunks(per)
            .map(|c| s.spawn(move || c.iter().map(|l| parse_line(l, cfg)).collect::<Vec<_>>()))
            .collect();
        handles.into_iter().flat_map(|h| h.join().expect("filter worker panicked")).collect()
    })
}

/// Keys mode: "y,x..." rows (no meta) -> contamination keys, one hex per line.
pub fn key_of_row(line: &str, dim: usize) -> Option<u64> {
    let v: Vec<f32> = line.split(',').map(|t| t.trim().parse::<f32>()).collect::<Result<_, _>>().ok()?;
    if v.len() != dim + 1 || v.iter().any(|x| !x.is_finite()) {
        return None;
    }
    Some(feature_key(&v[1..]))
}

/// Convert a validated image into a CSV row compatible with the photo modality:
/// `width,height,corrupt_flag|y,x1..xD` where features are derived from metadata only.
pub fn image_row(path: &str, dim: usize, y: f32) -> Option<String> {
    let (_fmt, w, h) = validate_image_file(path).ok()?;
    let mut feats: Vec<f32> = bmp_grid(path)
        .unwrap_or_else(|| vec![w as f32, h as f32, w as f32 / h as f32]);
    feats.resize(dim, 0.0);
    if feats.iter().any(|v| !v.is_finite() || v.abs() > 1e4) {
        return None;
    }
    let meta = format!("{w},{h},0");
    let feat_str = std::iter::once(y.to_string())
        .chain(feats.iter().map(|v| v.to_string()))
        .collect::<Vec<_>>()
        .join(",");
    Some(format!("{meta}|{feat_str}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Cfg {
        Cfg { modality: Modality::Text, dim: 4, contam: HashSet::new() }
    }

    fn feats(i: u32) -> Vec<f32> {
        let x = i as f32;
        vec![0.0, x.sin(), (x * 0.37).cos(), (x * 1.13).sin() * 3.0, (i % 97) as f32]
    }

    #[test]
    fn duplicate_documents_are_rejected_and_counted() {
        let c = cfg();
        let mut s = Sink::with_capacity(1000);
        assert!(s.accept(Outcome::Keep(feats(1)), &c).is_some());
        assert!(s.accept(Outcome::Keep(feats(1)), &c).is_none());
        assert_eq!(s.stats.reasons.get("duplicate").copied(), Some(1));
    }

    #[test]
    fn well_sized_sink_is_not_saturated_after_expected_load() {
        let c = cfg();
        let n = 20_000u32;
        let mut s = Sink::with_capacity(n as usize);
        let mut kept = 0u64;
        for i in 0..n {
            if s.accept(Outcome::Keep(feats(i)), &c).is_some() {
                kept += 1;
            }
        }
        assert!(kept as f64 > 0.99 * n as f64, "kept only {kept} of {n} unique docs");
        assert!(!s.bloom_saturated());
        assert!(s.bloom_json().contains("bloom_fill_ratio"));
    }

    #[test]
    fn image_row_produces_dim_columns_and_parses() {
        const PNG_BYTES: &[u8] = &[
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
            0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
            0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
            0x08, 0x02, 0x00, 0x00, 0x00, 0x94, 0x7F, 0x0E, 0x9F,
            0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54,
            0x08, 0xD7, 0x63, 0xF8, 0x0F, 0x00, 0x01, 0x01,
            0x00, 0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4,
            0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44,
            0xAE, 0x42, 0x60, 0x82,
        ];
        let tmp = std::env::temp_dir().join(format!("ttb_test_{}.png", std::process::id()));
        std::fs::write(&tmp, PNG_BYTES).unwrap();
        let dim = 8;
        let row = image_row(tmp.to_str().unwrap(), dim, 1.0).expect("image_row should succeed");
        std::fs::remove_file(&tmp).ok();
        let cfg = Cfg { modality: Modality::Photo, dim, contam: HashSet::new() };
        match parse_line(&row, &cfg) {
            Outcome::Keep(feats) => {
                assert_eq!(feats.len(), dim + 1, "features should have y + dim columns");
            }
            Outcome::Drop(r) => {
                // 1x1 PNG is below the 16px minimum dimension guard.
                assert_eq!(r, "photo_dims", "unexpected drop reason: {r}");
            }
        }
        let parts: Vec<&str> = row.split('|').collect();
        let feats_count = parts[1].split(',').count();
        assert_eq!(feats_count, dim + 1, "row should have y + dim = {} columns", dim + 1);
    }
}
