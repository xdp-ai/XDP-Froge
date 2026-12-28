use safetensors_io::{self as st, Sidecar, STAB};
use xdp_logging::{eprintln, println};
use std::{env, fs, process};

fn arg(a: &[String], i: usize) -> Result<&str, String> {
    a.get(i).map(|s| s.as_str()).ok_or_else(|| format!("missing argument {i}"))
}

fn sidecar_path(p: &str) -> String {
    match p.strip_suffix(".safetensors") {
        Some(s) => format!("{s}.axis.json"),
        None => format!("{p}.axis.json"),
    }
}

fn inspect(p: &str) -> Result<String, String> {
    let (hl, entries) = st::header(p)?;
    let file = fs::metadata(p).map_err(|e| e.to_string())?.len();
    let mut total = 0usize;
    let mut items = Vec::new();
    for e in &entries {
        let n: usize = e.shape.iter().product();
        total += n;
        let shape = e.shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
        items.push(format!(
            "{{\"name\":\"{}\",\"dtype\":\"{}\",\"shape\":[{}],\"params\":{}}}",
            e.name, e.dtype, shape, n
        ));
    }
    Ok(format!(
        "{{\"file\":\"{p}\",\"file_bytes\":{file},\"header_bytes\":{hl},\"tensor_count\":{},\"total_params\":{total},\"tensors\":[{}]}}",
        entries.len(),
        items.join(",")
    ))
}

fn expand(input: &str, out: &str, k: usize, seed: u64) -> Result<String, String> {
    let mut ts = st::read(input)?;
    let dim = st::expand_stacks(&mut ts, k, seed)?;
    let bytes = st::write(out, &ts)?;
    let mut u0 = vec![0f32; dim];
    u0[0] = 1.0;
    let stacks: Vec<(Vec<f32>, f32)> = (0..k).map(|_| (u0.clone(), 0.05)).collect();
    let metrics = [("stacks_added", k as f64), ("out_bytes", bytes as f64)];
    st::write_sidecar(
        &sidecar_path(out),
        &Sidecar { u_t: &u0, alpha: 0.05, stability: &STAB, stacks: &stacks, metrics: &metrics },
    )?;
    Ok(format!("{{\"out\":\"{out}\",\"bytes\":{bytes},\"stacks_added\":{k},\"dim\":{dim}}}"))
}

fn main() {
    let a: Vec<String> = env::args().skip(1).collect();
    let res = match a.first().map(String::as_str) {
        Some("inspect") => arg(&a, 1).and_then(inspect),
        Some("expand") => (|| -> Result<String, String> {
            let k: usize = arg(&a, 3)?.parse().map_err(|_| "bad stacks value".to_string())?;
            let seed: u64 = arg(&a, 4)?.parse().map_err(|_| "bad seed value".to_string())?;
            expand(arg(&a, 1)?, arg(&a, 2)?, k, seed)
        })(),
        _ => Err("usage: ttb-st inspect <file> | expand <in> <out> <stacks> <seed>".to_string()),
    };
    match res {
        Ok(s) => println!("{s}"),
        Err(e) => {
            eprintln!("ttb-st: {e}");
            process::exit(1);
        }
    }
}
