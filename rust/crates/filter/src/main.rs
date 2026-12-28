use filter::{image_row, key_of_row, parse_chunk, fmt_row, Cfg, Modality, Sink};
use xdp_logging::eprintln;
use std::collections::HashSet;
use std::io::{self, BufRead, BufWriter, Write};
use std::time::Instant;

fn arg(a: &[String], k: &str) -> Option<String> {
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned()
}

fn write_atomic(path: &str, body: &str) -> Result<(), String> {
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, body).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())
}

fn run(a: &[String]) -> Result<(), String> {
    let dim: usize = arg(a, "--dim").ok_or("missing --dim")?.parse().map_err(|_| "bad --dim")?;
    let threads: usize = arg(a, "--threads").and_then(|v| v.parse().ok()).unwrap_or(2);
    let chunk: usize = arg(a, "--chunk").and_then(|v| v.parse().ok()).unwrap_or(4096).max(1);
    let y_val: f32 = arg(a, "--y").and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let stdin = io::stdin();
    let mut out = BufWriter::new(io::stdout().lock());
    // --file mode: read rows from a file path (alternative to stdin).
    if let Some(fp) = arg(a, "--file") {
        let modality = arg(a, "--modality").and_then(|m| Modality::parse(&m)).ok_or("missing or unknown --modality")?;
        let contam: HashSet<u64> = match arg(a, "--contam") {
            Some(p) => std::fs::read_to_string(&p)
                .map_err(|e| e.to_string())?
                .lines()
                .filter_map(|l| u64::from_str_radix(l.trim(), 16).ok())
                .collect(),
            None => HashSet::new(),
        };
        let cfg = Cfg { modality, dim, contam };
        let mut sink = Sink::new();
        let t0 = Instant::now();
        let mut buf: Vec<String> = Vec::with_capacity(chunk);
        let f = std::fs::File::open(&fp).map_err(|e| format!("cannot open {fp}: {e}"))?;
        let mut lines = std::io::BufReader::new(f).lines();
        loop {
            buf.clear();
            for line in lines.by_ref().take(chunk) {
                buf.push(line.map_err(|e| e.to_string())?);
            }
            if buf.is_empty() {
                break;
            }
            for o in parse_chunk(&buf, &cfg, threads) {
                if let Some(feats) = sink.accept(o, &cfg) {
                    writeln!(out, "{}", fmt_row(&feats)).map_err(|e| e.to_string())?;
                }
            }
        }
        out.flush().map_err(|e| e.to_string())?;
        let secs = t0.elapsed().as_secs_f64().max(1e-9);
        let reasons: Vec<String> = sink.stats.reasons.iter().map(|(k, v)| format!("\"{k}\":{v}")).collect();
        let report = format!(
            "{{\"type\":\"filter\",\"modality\":\"{}\",\"mode\":\"file\",\"docs_in\":{},\"docs_out\":{},\"docs_per_s\":{:.1},\"drop_reasons\":{{{}}},{}}}\n",
            modality_name(modality),
            sink.stats.docs_in,
            sink.stats.docs_out,
            sink.stats.docs_in as f64 / secs,
            reasons.join(","),
            sink.bloom_json()
        );
        if let Some(p) = arg(a, "--report") {
            write_atomic(&p, &report)?;
        }
        eprint!("{report}");
        return Ok(());
    }

    if a.iter().any(|x| x == "--keys") {
        for line in stdin.lock().lines() {
            let line = line.map_err(|e| e.to_string())?;
            if let Some(k) = key_of_row(line.trim(), dim) {
                writeln!(out, "{k:016x}").map_err(|e| e.to_string())?;
            }
        }
        out.flush().map_err(|e| e.to_string())?;
        return Ok(());
    }

    // Image mode: read image file paths from stdin, validate headers, output CSV rows.
    if a.iter().any(|x| x == "--images") {
        let modality = Modality::Photo;
        let contam: HashSet<u64> = match arg(a, "--contam") {
            Some(p) => std::fs::read_to_string(&p)
                .map_err(|e| e.to_string())?
                .lines()
                .filter_map(|l| u64::from_str_radix(l.trim(), 16).ok())
                .collect(),
            None => HashSet::new(),
        };
        let cfg = Cfg { modality, dim, contam };
        let mut sink = Sink::new();
        let t0 = Instant::now();
        let mut lines = stdin.lock().lines();
        loop {
            let line = match lines.next() {
                Some(Ok(l)) => l,
                Some(Err(e)) => return Err(e.to_string()),
                None => break,
            };
            let path = line.trim();
            if path.is_empty() {
                continue;
            }
            match image_row(path, dim, y_val) {
                Some(row) => {
                    let o = filter::parse_line(&row, &cfg);
                    if let Some(feats) = sink.accept(o, &cfg) {
                        writeln!(out, "{}", fmt_row(&feats)).map_err(|e| e.to_string())?;
                    }
                }
                None => {
                    sink.stats.docs_in += 1;
                    *sink.stats.reasons.entry("invalid_image").or_insert(0) += 1;
                }
            }
        }
        out.flush().map_err(|e| e.to_string())?;
        let secs = t0.elapsed().as_secs_f64().max(1e-9);
        let reasons: Vec<String> = sink.stats.reasons.iter().map(|(k, v)| format!("\"{k}\":{v}")).collect();
        let report = format!(
            "{{\"type\":\"filter\",\"modality\":\"photo\",\"mode\":\"images\",\"docs_in\":{},\"docs_out\":{},\"docs_per_s\":{:.1},\"drop_reasons\":{{{}}},{}}}\n",
            sink.stats.docs_in,
            sink.stats.docs_out,
            sink.stats.docs_in as f64 / secs,
            reasons.join(","),
            sink.bloom_json()
        );
        if let Some(p) = arg(a, "--report") {
            write_atomic(&p, &report)?;
        }
        eprint!("{report}");
        return Ok(());
    }

    let modality = arg(a, "--modality").and_then(|m| Modality::parse(&m)).ok_or("missing or unknown --modality")?;
    let contam: HashSet<u64> = match arg(a, "--contam") {
        Some(p) => std::fs::read_to_string(&p)
            .map_err(|e| e.to_string())?
            .lines()
            .filter_map(|l| u64::from_str_radix(l.trim(), 16).ok())
            .collect(),
        None => HashSet::new(),
    };
    let cfg = Cfg { modality, dim, contam };
    let mut sink = Sink::new();
    let t0 = Instant::now();
    let mut buf: Vec<String> = Vec::with_capacity(chunk);
    let mut lines = stdin.lock().lines();
    loop {
        buf.clear();
        for line in lines.by_ref().take(chunk) {
            buf.push(line.map_err(|e| e.to_string())?);
        }
        if buf.is_empty() {
            break;
        }
        for o in parse_chunk(&buf, &cfg, threads) {
            if let Some(feats) = sink.accept(o, &cfg) {
                writeln!(out, "{}", fmt_row(&feats)).map_err(|e| e.to_string())?;
            }
        }
    }
    out.flush().map_err(|e| e.to_string())?;
    let secs = t0.elapsed().as_secs_f64().max(1e-9);
    let reasons: Vec<String> = sink.stats.reasons.iter().map(|(k, v)| format!("\"{k}\":{v}")).collect();
    let report = format!(
        "{{\"type\":\"filter\",\"modality\":\"{}\",\"docs_in\":{},\"docs_out\":{},\"docs_per_s\":{:.1},\"drop_reasons\":{{{}}},{}}}\n",
        modality_name(modality),
        sink.stats.docs_in,
        sink.stats.docs_out,
        sink.stats.docs_in as f64 / secs,
        reasons.join(","),
        sink.bloom_json()
    );
    if let Some(p) = arg(a, "--report") {
        write_atomic(&p, &report)?;
    }
    eprint!("{report}");
    Ok(())
}

fn modality_name(m: Modality) -> &'static str {
    match m {
        Modality::Text => "text",
        Modality::Photo => "photo",
        Modality::Video => "video",
        Modality::ThreeD => "3d",
        Modality::Audio => "audio",
        Modality::Mixed => "mixed",
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = run(&a) {
        eprintln!("ttb-filter: {e}");
        std::process::exit(1);
    }
}
