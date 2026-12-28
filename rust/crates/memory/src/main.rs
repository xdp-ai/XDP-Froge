use memory::{build, build_child_budgeted, query, sample, stats};
use xdp_logging::{eprintln, println};

/// Removes `--name value` from the argument list and returns the value.
fn take_flag(a: &mut Vec<String>, name: &str) -> Result<Option<String>, String> {
    match a.iter().position(|x| x == name) {
        None => Ok(None),
        Some(i) => {
            let v = a.get(i + 1).cloned().ok_or_else(|| format!("{name} needs a value"))?;
            a.drain(i..=i + 1);
            Ok(Some(v))
        }
    }
}

fn run(a: &[String], spill_dir: Option<&str>, max_ram_mb: usize) -> Result<String, String> {
    match a.first().map(String::as_str) {
        Some("build") if a.len() == 3 => {
            let (n, dim) = build(&a[1], &a[2])?;
            Ok(format!("{{\"index\":\"{}\",\"count\":{n},\"dim\":{dim}}}", a[2]))
        }
        Some("stats") if a.len() == 2 => {
            let (dim, n) = stats(&a[1])?;
            Ok(format!("{{\"index\":\"{}\",\"count\":{n},\"dim\":{dim}}}", a[1]))
        }
        Some("query") if a.len() == 4 => {
            let k: usize = a[3].parse().map_err(|_| "bad k")?;
            let hits = query(&a[1], &a[2], k)?;
            Ok(hits
                .iter()
                .map(|(q, r, i, s)| format!("{q},{r},{i},{s}"))
                .collect::<Vec<_>>()
                .join("\n"))
        }
        Some("sample") if a.len() == 5 => {
            let cap: usize = a[2].parse().map_err(|_| "bad cap")?;
            let seed: u64 = a[3].parse().map_err(|_| "bad seed")?;
            if a[4].contains('|') {
                return Err("label must not contain '|'".into());
            }
            Ok(sample(&a[1], cap, seed, &a[4])?.join("\n"))
        }
        // child <parent_mem_dir|none> <episode.json> <train.csv> <out_mem_dir> <seed> <cap>
        Some("child") if a.len() == 7 => {
            let parent = if a[1] == "none" { None } else { Some(a[1].as_str()) };
            let episode: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(&a[2]).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            let seed: u64 = a[5].parse().map_err(|_| "bad seed")?;
            let cap: usize = a[6].parse().map_err(|_| "bad cap")?;
            let (meta, spilled) =
                build_child_budgeted(&a[4], parent, episode, &a[3], seed, cap, max_ram_mb, spill_dir)?;
            let spill_mb = spilled as f64 / 1_048_576.0;
            Ok(format!(
                "{{\"items_count\":{},\"dim\":{},\"ssd_spill_mb\":{spill_mb:.3}}}",
                meta["items_count"], meta["dim"]
            ))
        }
        _ => Err("usage: ttb-mem [--spill-dir DIR] [--max-ram-mb N] build <in.csv> <out.index> | stats <index> | query <index> <queries.csv> <k> | sample <in.csv> <cap> <seed> <label> | child <parent_mem|none> <episode.json> <train.csv> <out_dir> <seed> <cap>".into()),
    }
}

fn main() {
    let mut a: Vec<String> = std::env::args().skip(1).collect();
    let parsed = (|| -> Result<(Option<String>, usize), String> {
        let spill = take_flag(&mut a, "--spill-dir")?;
        let mb = take_flag(&mut a, "--max-ram-mb")?
            .map(|v| v.parse::<usize>().map_err(|_| format!("bad --max-ram-mb: {v}")))
            .transpose()?
            .unwrap_or(0);
        Ok((spill, mb))
    })();
    let (spill, mb) = match parsed {
        Ok(v) => v,
        Err(e) => {
            eprintln!("ttb-mem: {e}");
            std::process::exit(1);
        }
    };
    match run(&a, spill.as_deref(), mb) {
        Ok(s) => println!("{s}"),
        Err(e) => {
            eprintln!("ttb-mem: {e}");
            std::process::exit(1);
        }
    }
}
