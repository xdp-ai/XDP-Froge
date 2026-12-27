//! Semantic memory index: scalar-quantized (int8 + per-vector scale and norm) flat vectors.
//! File layout: MAGIC(8) | dim u32 | count u32 | count × (scale f32 | norm f32 | dim × i8).
//! Queries stream the index one record at a time, so RAM is bounded by queries × k.
pub mod spill;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};

pub const MAGIC: &[u8; 8] = b"TTBMEM1\0";

fn es<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

pub fn quantize(x: &[f32]) -> (f32, f32, Vec<i8>) {
    let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-12);
    let scale = amax / 127.0;
    let q = x.iter().map(|v| (v / scale).round().clamp(-127.0, 127.0) as i8).collect();
    (scale, norm, q)
}

fn parse_vec(line: &str) -> Option<Vec<f32>> {
    let v: Vec<f32> = line.split(',').map(|t| t.trim().parse::<f32>()).collect::<Result<_, _>>().ok()?;
    if v.is_empty() || v.iter().any(|x| !x.is_finite()) { None } else { Some(v) }
}

/// Builds an index from a CSV of vectors (one per line). Returns (count, dim).
pub fn build(csv: &str, out: &str) -> Result<(u32, usize), String> {
    let tmp = format!("{out}.tmp");
    let mut f = BufWriter::new(File::create(&tmp).map_err(es)?);
    f.write_all(MAGIC).map_err(es)?;
    f.write_all(&0u32.to_le_bytes()).map_err(es)?;
    f.write_all(&0u32.to_le_bytes()).map_err(es)?;
    let (mut dim, mut count) = (0usize, 0u32);
    for line in BufReader::new(File::open(csv).map_err(es)?).lines() {
        let line = line.map_err(es)?;
        let Some(v) = parse_vec(line.trim()) else { continue };
        if dim == 0 {
            dim = v.len();
        }
        if v.len() != dim {
            continue;
        }
        let (scale, norm, q) = quantize(&v);
        f.write_all(&scale.to_le_bytes()).map_err(es)?;
        f.write_all(&norm.to_le_bytes()).map_err(es)?;
        f.write_all(&q.iter().map(|b| *b as u8).collect::<Vec<u8>>()).map_err(es)?;
        count += 1;
    }
    f.flush().map_err(es)?;
    let mut file = f.into_inner().map_err(|e| e.to_string())?;
    file.seek(SeekFrom::Start(8)).map_err(es)?;
    file.write_all(&(dim as u32).to_le_bytes()).map_err(es)?;
    file.write_all(&count.to_le_bytes()).map_err(es)?;
    file.sync_all().map_err(es)?;
    drop(file);
    std::fs::rename(&tmp, out).map_err(es)?;
    Ok((count, dim))
}

pub fn stats(index: &str) -> Result<(usize, u32), String> {
    let mut f = File::open(index).map_err(es)?;
    let mut h = [0u8; 16];
    f.read_exact(&mut h).map_err(es)?;
    if &h[..8] != MAGIC {
        return Err("not a TTBMEM1 index".into());
    }
    let dim = u32::from_le_bytes([h[8], h[9], h[10], h[11]]) as usize;
    let count = u32::from_le_bytes([h[12], h[13], h[14], h[15]]);
    Ok((dim, count))
}

/// Top-k cosine retrieval. Returns hits as (query_index, rank, item_index, score).
pub fn query(index: &str, queries_csv: &str, k: usize) -> Result<Vec<(usize, usize, u32, f32)>, String> {
    let (dim, count) = stats(index)?;
    let mut qs: Vec<(Vec<f32>, f32)> = Vec::new();
    for line in BufReader::new(File::open(queries_csv).map_err(es)?).lines() {
        let line = line.map_err(es)?;
        if let Some(v) = parse_vec(line.trim()) {
            if v.len() == dim {
                let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                qs.push((v, n));
            }
        }
    }
    let mut tops: Vec<Vec<(f32, u32)>> = vec![Vec::with_capacity(k + 1); qs.len()];
    let mut rdr = BufReader::new(File::open(index).map_err(es)?);
    rdr.seek(SeekFrom::Start(16)).map_err(es)?;
    let mut rec = vec![0u8; 8 + dim];
    for item in 0..count {
        rdr.read_exact(&mut rec).map_err(es)?;
        let scale = f32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
        let norm = f32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]).max(1e-12);
        let items: &[u8] = &rec[8..];
        for (qi, (q, qn)) in qs.iter().enumerate() {
            let dot: f32 = q.iter().zip(items).map(|(a, b)| a * (*b as i8) as f32).sum::<f32>() * scale;
            let score = dot / (qn * norm);
            let top = &mut tops[qi];
            if top.len() < k || score > top[top.len() - 1].0 {
                top.push((score, item));
                top.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                top.truncate(k);
            }
        }
    }
    let mut out = Vec::new();
    for (qi, top) in tops.iter().enumerate() {
        for (rank, (score, item)) in top.iter().enumerate() {
            out.push((qi, rank, *item, *score));
        }
    }
    Ok(out)
}

/// Reservoir sample (Algorithm R) of at most `cap` non-empty rows from a CSV file.
/// Each returned line is `label|<row>`, so the caller can tag rows with their modality.
pub fn sample(csv: &str, cap: usize, seed: u64, label: &str) -> Result<Vec<String>, String> {
    let file = std::fs::File::open(csv).map_err(|e| e.to_string())?;
    let mut state = seed;
    let mut out: Vec<String> = Vec::with_capacity(cap);
    let mut seen: u64 = 0;
    for line in std::io::BufReader::new(file).lines() {
        let line = line.map_err(|e| e.to_string())?;
        let row = line.trim();
        if row.is_empty() {
            continue;
        }
        seen += 1;
        if out.len() < cap {
            out.push(format!("{label}|{row}"));
        } else {
            let j = splitmix64(&mut state) % seen;
            if (j as usize) < cap {
                out[j as usize] = format!("{label}|{row}");
            }
        }
    }
    Ok(out)
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

// ---------------------------------------------------------------------------
// Child memory construction (episodes, prototypes, bridges, memory.meta.json).
// Ported from the former python/memory.py build_child. Same on-disk layout.
// ---------------------------------------------------------------------------

pub const EXEMPLAR_CAP: usize = 1024;
pub const LINK_THRESHOLD: f64 = 0.5;

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let na = a.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
    let nb = b.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
    a.iter().zip(b).map(|(p, q)| p * q).sum::<f64>() / (na * nb)
}

fn r6(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
}

fn r4(v: f64) -> f64 {
    (v * 1e4).round() / 1e4
}

fn write_atomic(path: &std::path::Path, text: &str) -> Result<(), String> {
    let tmp = std::path::PathBuf::from(format!("{}.tmp", path.display()));
    std::fs::write(&tmp, text).map_err(es)?;
    std::fs::rename(&tmp, path).map_err(es)
}

/// Builds a child memory from the parent's memory (read-only) plus a reservoir sample
/// of `train_csv`. Writes memory.exemplars.csv, memory.index and memory.meta.json into
/// `mem_dir` and returns the meta document.
/// Candidate selection key: a function of (seed, idx) only, so the chosen subset does not
/// depend on the RAM budget or on how the input is chunked.
fn pick_key(seed: u64, idx: u64) -> u64 {
    let mut st = seed ^ idx.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    splitmix64(&mut st)
}

/// Streams candidates: parent exemplars (origin 0), then every row of the train file (origin 1).
struct Candidates {
    labels: Vec<String>,
    parent: Option<std::io::BufReader<std::fs::File>>,
    parent_pos: usize,
    train: std::io::BufReader<std::fs::File>,
    modality: String,
    seed: u64,
    idx: u64,
}

impl Iterator for Candidates {
    type Item = Result<spill::Rec, String>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.parent_pos < self.labels.len() {
            let reader = self.parent.as_mut()?;
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) => return Some(Err("parent exemplars: fewer rows than items".into())),
                    Ok(_) if line.trim().is_empty() => continue,
                    Ok(_) => break,
                    Err(e) => return Some(Err(es(e))),
                }
            }
            let rec = spill::Rec {
                key: pick_key(self.seed, self.idx),
                idx: self.idx,
                origin: 0,
                label: self.labels[self.parent_pos].clone(),
                row: line.trim().to_string(),
            };
            self.parent_pos += 1;
            self.idx += 1;
            return Some(Ok(rec));
        }
        loop {
            let mut line = String::new();
            match self.train.read_line(&mut line) {
                Ok(0) => return None,
                Ok(_) => {}
                Err(e) => return Some(Err(es(e))),
            }
            let row = line.trim();
            if row.is_empty() {
                continue;
            }
            let rec = spill::Rec {
                key: pick_key(self.seed, self.idx),
                idx: self.idx,
                origin: 1,
                label: self.modality.clone(),
                row: row.to_string(),
            };
            self.idx += 1;
            return Some(Ok(rec));
        }
    }
}

/// Builds a child memory from the parent's memory (read-only) plus the train file.
///
/// Selection is a bottom-k sample over all candidates (uniform without replacement). It is
/// computed with an external merge sort, so RAM stays within `max_ram_mb` (0 = unlimited).
/// Sorted runs that do not fit are written to `spill_base` (default: `mem_dir`) and removed
/// when this call returns, on success or failure. Returns the meta document and the bytes
/// actually written to spill files.
#[allow(clippy::too_many_arguments)]
pub fn build_child_budgeted(
    mem_dir: &str,
    parent_mem_dir: Option<&str>,
    mut episode: serde_json::Value,
    train_csv: &str,
    seed: u64,
    cap: usize,
    max_ram_mb: usize,
    spill_base: Option<&str>,
) -> Result<(serde_json::Value, u64), String> {
    use serde_json::{json, Value};
    use std::path::Path;

    let dir = Path::new(mem_dir);
    std::fs::create_dir_all(dir).map_err(es)?;
    let modality = episode["modality"].as_str().ok_or("episode.modality missing")?.to_string();

    let (labels, mut episodes, mut protos, parent_reader) = match parent_mem_dir {
        Some(pm) => {
            let pm = Path::new(pm);
            let meta: Value = serde_json::from_str(&std::fs::read_to_string(pm.join("memory.meta.json")).map_err(es)?)
                .map_err(es)?;
            let labels: Vec<String> = meta["items"]
                .as_array()
                .ok_or("parent meta: items")?
                .iter()
                .map(|v| v.as_str().unwrap_or("").to_string())
                .collect();
            let eps = meta["episodes"].as_array().ok_or("parent meta: episodes")?.clone();
            let protos: Vec<Vec<f64>> = meta["episode_prototypes"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .map(|p| p.as_array().map(|v| v.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect()).unwrap_or_default())
                        .collect()
                })
                .unwrap_or_default();
            let reader = BufReader::new(std::fs::File::open(pm.join("memory.exemplars.csv")).map_err(es)?);
            (labels, eps, protos, Some(reader))
        }
        None => (Vec::new(), Vec::new(), Vec::new(), None),
    };

    let budget = max_ram_mb.saturating_mul(1 << 20);
    let mut spill = spill::SpillDir::create(spill_base.map(Path::new).unwrap_or(dir))?;
    let candidates = Candidates {
        labels,
        parent: parent_reader,
        parent_pos: 0,
        train: BufReader::new(std::fs::File::open(train_csv).map_err(es)?),
        modality: modality.clone(),
        seed,
        idx: 0,
    };
    let by_key = spill::sort_by(Box::new(candidates), budget, &mut spill, |a, b| {
        (a.key, a.idx).cmp(&(b.key, b.idx))
    })?;
    let picked: spill::Source = Box::new(by_key.take(cap));
    let by_idx = spill::sort_by(picked, budget, &mut spill, |a, b| a.idx.cmp(&b.idx))?;

    // Stream the selected rows into the exemplar and vector files, in original order.
    let exemplars_tmp = dir.join("memory.exemplars.csv.tmp");
    let vectors = dir.join("memory.vectors.csv");
    let mut ex_w = BufWriter::new(std::fs::File::create(&exemplars_tmp).map_err(es)?);
    let mut vec_w = BufWriter::new(std::fs::File::create(&vectors).map_err(es)?);
    let mut labels_out: Vec<String> = Vec::new();
    let mut proto_sum: Vec<f64> = Vec::new();
    let mut new_n = 0usize;
    for item in by_idx {
        let rec = item?;
        writeln!(ex_w, "{}", rec.row).map_err(es)?;
        let x = rec.row.split_once(',').map(|(_, x)| x).unwrap_or("");
        writeln!(vec_w, "{x}").map_err(es)?;
        if rec.origin == 1 {
            let v: Vec<f64> = x.split(',').filter_map(|t| t.trim().parse().ok()).collect();
            if proto_sum.is_empty() {
                proto_sum = vec![0.0; v.len()];
            }
            if v.len() == proto_sum.len() {
                for (s, q) in proto_sum.iter_mut().zip(&v) {
                    *s += q;
                }
            }
            new_n += 1;
        }
        labels_out.push(rec.label);
    }
    ex_w.flush().map_err(es)?;
    vec_w.flush().map_err(es)?;
    drop(ex_w);
    drop(vec_w);
    if labels_out.is_empty() {
        return Err("no candidate rows: train file is empty".into());
    }
    std::fs::rename(&exemplars_tmp, dir.join("memory.exemplars.csv")).map_err(es)?;

    let index = dir.join("memory.index");
    let (count, dim) = build(&vectors.to_string_lossy(), &index.to_string_lossy())?;
    std::fs::remove_file(&vectors).map_err(es)?;
    let index_info = json!({"index": index.to_string_lossy(), "count": count, "dim": dim});

    let proto: Vec<f64> = if new_n == 0 {
        Vec::new()
    } else {
        proto_sum.iter().map(|s| r6(s / new_n as f64)).collect()
    };
    episode
        .as_object_mut()
        .ok_or("episode must be a JSON object")?
        .insert("items_added".into(), json!(new_n));
    episodes.push(episode);
    protos.push(proto);

    let mut bridges = Vec::new();
    for a in 0..episodes.len() {
        for b in (a + 1)..episodes.len() {
            let (pa, pb) = (&protos[a], &protos[b]);
            if pa.is_empty() || pb.is_empty() || pa.len() != pb.len() {
                continue;
            }
            let ma = episodes[a]["modality"].as_str().unwrap_or("");
            let mb = episodes[b]["modality"].as_str().unwrap_or("");
            if ma == mb {
                continue;
            }
            let s = cosine(pa, pb);
            if s >= LINK_THRESHOLD {
                bridges.push(json!({"from": a, "to": b, "cos": r4(s)}));
            }
        }
    }

    // Episodes are stored without prototypes; prototypes live in episode_prototypes.
    let stored_eps: Vec<Value> = episodes
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let mut o = e.as_object().cloned().unwrap_or_default();
            o.remove("prototype");
            o.insert("prototype_dim".into(), json!(protos.get(i).map_or(0, |p| p.len())));
            Value::Object(o)
        })
        .collect();
    let meta = json!({
        "version": 1,
        "index": "memory.index",
        "exemplars": "memory.exemplars.csv",
        "items": labels_out,
        "items_count": labels_out.len(),
        "dim": dim,
        "episodes": stored_eps,
        "episode_prototypes": protos,
        "bridges": bridges,
        "index_info": index_info,
    });
    write_atomic(&dir.join("memory.meta.json"), &(serde_json::to_string_pretty(&meta).map_err(es)? + "\n"))?;
    let spilled = spill.bytes;
    drop(spill); // removes the spill directory now, not at end of scope
    Ok((meta, spilled))
}

/// In-memory child build (no RAM budget, no spill). Kept for callers that do not need spill.
pub fn build_child(
    mem_dir: &str,
    parent_mem_dir: Option<&str>,
    episode: serde_json::Value,
    train_csv: &str,
    seed: u64,
    cap: usize,
) -> Result<serde_json::Value, String> {
    build_child_budgeted(mem_dir, parent_mem_dir, episode, train_csv, seed, cap, 0, None).map(|(m, _)| m)
}
