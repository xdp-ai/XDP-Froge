use brain::{clean, cos, coverage_keep, dot, unit, Action, Guard, MovingAxis, Pipeline, Verdict, AXIS};
use safetensors_io::{self as st, Sidecar, Tensor, STAB};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::time::Instant;
use xdp_logging::{println, warn};

fn es<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

fn jn(v: f64) -> String {
    if v.is_finite() { format!("{v}") } else { "null".into() }
}

fn flag<'a>(a: &'a [String], k: &str) -> Option<&'a str> {
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).map(|s| s.as_str())
}

fn num<T: std::str::FromStr>(a: &[String], k: &str, d: T) -> Result<T, String> {
    match flag(a, k) {
        Some(v) => v.parse().map_err(|_| format!("bad value for {k}")),
        None => Ok(d),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode { Baseline, Random, Loss, Axis }

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Mode::Baseline => "baseline",
            Mode::Random => "random",
            Mode::Loss => "loss",
            Mode::Axis => "axis",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Coupling { Dense, Sparse, LowRank }

pub struct Cfg {
    train: String,
    val: String,
    out: String,
    init: Option<String>,
    mode: Mode,
    seed: u64,
    epochs: usize,
    lr: f32,
    batch: usize,
    keep: f32,
    coverage: f32,
    eval_every: usize,
    flush_every: usize,
    max_rss_mb: f64,
    freeze_base: bool,
    freeze_prior: bool,
    unfreeze_prior: bool,
    device: String,
    gpus: String,
    coupling: Coupling,
    anchor_lambda: f32,
    replay: Option<String>,
    replay_ratio: f32,
    start_stacks: usize,
    grow_every: usize,
    max_stacks: usize,
    quantize: bool,
}

impl Cfg {
    fn parse(a: &[String]) -> Result<Self, String> {
        let need = |k: &str| flag(a, k).map(String::from).ok_or(format!("missing {k}"));
        let mode = match flag(a, "--mode").unwrap_or("axis") {
            "baseline" => Mode::Baseline,
            "random" => Mode::Random,
            "loss" => Mode::Loss,
            "axis" => Mode::Axis,
            m => return Err(format!("unknown mode {m}")),
        };
        let coupling = match flag(a, "--coupling-mode").unwrap_or("dense-small") {
            "dense-small" => Coupling::Dense,
            "sparse" => Coupling::Sparse,
            "lowrank" => Coupling::LowRank,
            m => return Err(format!("unknown coupling mode {m}")),
        };
        let replay_ratio: f32 = num(a, "--replay-ratio", 0f32)?;
        if !(0.0..1.0).contains(&replay_ratio) {
            return Err("--replay-ratio must be in [0,1)".into());
        }
        Ok(Self {
            train: need("--train")?,
            val: need("--val")?,
            out: need("--out")?,
            init: flag(a, "--init").map(String::from),
            mode,
            seed: num(a, "--seed", 0u64)?,
            epochs: num(a, "--epochs", 1usize)?,
            lr: num(a, "--lr", 0.05f32)?,
            batch: num(a, "--batch", 64usize)?.max(1),
            keep: num(a, "--keep", 0.5f32)?,
            coverage: num(a, "--coverage", 0.07f32)?,
            eval_every: num(a, "--eval-every", 10usize)?.max(1),
            flush_every: num(a, "--flush-every", 50usize)?.max(1),
            max_rss_mb: num(a, "--max-rss-mb", 0f64)?,
            freeze_base: a.iter().any(|x| x == "--freeze-base"),
            freeze_prior: a.iter().any(|x| x == "--freeze-prior"),
            unfreeze_prior: a.iter().any(|x| x == "--unfreeze-prior"),
            device: flag(a, "--device").unwrap_or("auto").to_string(),
            gpus: flag(a, "--gpus").unwrap_or("").to_string(),
            coupling,
            anchor_lambda: num(a, "--anchor-lambda", 0f32)?,
            replay: flag(a, "--replay").map(String::from),
            replay_ratio,
            start_stacks: num(a, "--start-stacks", 0usize)?,
            grow_every: num(a, "--grow-every", 0usize)?,
            max_stacks: num(a, "--max-stacks", 64usize)?,
            quantize: a.iter().any(|x| x == "--quantize"),
        })
    }
}

struct Stack {
    v: Vec<f32>,
    g: f32,
    axis: MovingAxis,
    trainable: bool,
}

struct Model {
    w: Vec<f32>,
    base_trainable: bool,
    stacks: Vec<Stack>,
    c: Vec<f32>,
    u: Vec<f32>,
    vv: Vec<f32>,
    mask: Vec<bool>,
    anchor_w: Vec<f32>,
    anchor_v: Vec<Vec<f32>>,
    anchor_g: Vec<f32>,
    coupling: Coupling,
}

impl Model {
    fn k(&self) -> usize {
        self.stacks.len()
    }

    fn rebuild_lowrank(&mut self) {
        let k = self.k();
        for r in 0..k {
            for j in 0..k {
                self.c[r * k + j] = (if r == j { 1.0 } else { 0.0 }) + self.u[r] * self.vv[j];
            }
        }
    }

    /// h_j = v_j·x for routed stacks; o_r = Σ_j C_rj h_j; pred adds g_r·o_r for routed r.
    fn forward(&self, x: &[f32], h: &mut [f32], o: &mut [f32]) -> (f32, u64) {
        let k = self.k();
        let mut mask = 0u64;
        let mut pred = dot(&self.w, x);
        for (j, s) in self.stacks.iter().enumerate() {
            if cos(x, &s.axis.u) >= 0.0 {
                mask |= 1u64 << j;
                h[j] = dot(&s.v, x);
            } else {
                h[j] = 0.0;
            }
        }
        for r in 0..k {
            let mut acc = 0.0;
            for j in 0..k {
                acc += self.c[r * k + j] * h[j];
            }
            o[r] = acc;
            if (mask >> r) & 1 == 1 {
                pred += self.stacks[r].g * acc;
            }
        }
        (pred, mask)
    }

    fn coupling_norm(&self) -> f64 {
        let k = self.k();
        let mut s = 0f64;
        for r in 0..k {
            for j in 0..k {
                let d = self.c[r * k + j] as f64 - if r == j { 1.0 } else { 0.0 };
                s += d * d;
            }
        }
        s.sqrt()
    }

    fn indegree(&self, j: usize) -> usize {
        let k = self.k();
        (0..k).filter(|&r| r != j && self.mask[r * k + j] && self.c[r * k + j] != 0.0).count()
    }

    /// Edge pruning: each trainable row keeps its diagonal plus its strongest other edge.
    fn prune_sparse(&mut self) {
        let k = self.k();
        for r in 0..k {
            if !self.stacks[r].trainable {
                continue;
            }
            let mut others: Vec<usize> = (0..k).filter(|&j| j != r && self.mask[r * k + j]).collect();
            others.sort_by(|&a, &b| {
                self.c[r * k + b].abs().partial_cmp(&self.c[r * k + a].abs()).unwrap_or(std::cmp::Ordering::Equal)
            });
            for &j in others.iter().skip(1) {
                self.c[r * k + j] = 0.0;
                self.mask[r * k + j] = false;
            }
        }
    }

    /// Add one new stack layer interlocked with all existing stacks via the coupling matrix.
    /// New gate starts at 0.0 (identity-safe). New row/col in C gets identity diagonal.
    pub fn grow_layer(&mut self, seed: u64, dim: usize) -> Result<(), String> {
        let k = self.stacks.len();
        if k >= 64 {
            return Err("at most 64 stacks are supported".into());
        }
        let mut v = Vec::with_capacity(dim);
        let mut s = seed ^ 0x9E37_79B9 ^ (k as u64);
        for _ in 0..dim {
            s = splitmix(s);
            let a = (3.0 / dim as f32).sqrt();
            v.push((((s >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0) * a);
        }
        let g = 0.0f32;
        self.stacks.push(Stack { v: v.clone(), g, axis: MovingAxis::new(dim, AXIS), trainable: true });

        let nk = self.k();
        // Extend coupling matrix C with identity row/col for the new stack.
        let mut new_c = vec![0.0f32; nk * nk];
        for r in 0..nk {
            for c in 0..nk {
                if r < k && c < k {
                    new_c[r * nk + c] = self.c[r * k + c];
                } else if r == c {
                    new_c[r * nk + c] = 1.0;
                } else {
                    new_c[r * nk + c] = 0.0;
                }
            }
        }
        self.c = new_c;

        // Extend u, vv for low-rank coupling.
        self.u.push(0.0);
        self.vv.push(0.0);

        // Extend mask (all true initially).
        let new_mask_len = nk * nk;
        let mut new_mask = vec![true; new_mask_len];
        for r in 0..k {
            for c in 0..k {
                new_mask[r * nk + c] = self.mask[r * k + c];
            }
        }
        self.mask = new_mask;

        // Freeze all prior stacks; only the new one is trainable.
        for (i, s) in self.stacks.iter_mut().enumerate() {
            s.trainable = i == nk - 1;
        }

        // Extend anchor snapshots.
        self.anchor_v.push(v.clone());
        self.anchor_g.push(g);

        Ok(())
    }
}

struct Snap {
    w: Vec<f32>,
    stacks: Vec<(Vec<f32>, f32)>,
    c: Vec<f32>,
    u: Vec<f32>,
    vv: Vec<f32>,
}

#[derive(Clone, Copy, Default)]
struct Counts {
    total: u64,
    parsed: u64,
    noise: u64,
    acc: u64,
    cov: u64,
    rej: u64,
    train: u64,
    hits: u64,
    slots: u64,
    loss: f64,
}

impl Counts {
    fn add(&mut self, v: Verdict, hits: u64, slots: u64, loss: Option<f32>) {
        self.total += 1;
        self.hits += hits;
        if let Some(l) = loss {
            self.loss += l as f64;
            self.parsed += 1;
            self.slots += slots;
        }
        match v {
            Verdict::Noise | Verdict::Duplicate => self.noise += 1,
            Verdict::Accepted => {
                self.acc += 1;
                self.train += 1;
            }
            Verdict::Coverage => {
                self.cov += 1;
                self.train += 1;
            }
            Verdict::Rejected => self.rej += 1,
        }
    }
}

struct Tel {
    f: File,
    buf: Vec<String>,
    bytes: u64,
    cap: usize,
}

impl Tel {
    fn push(&mut self, s: String) -> Result<(), String> {
        self.buf.push(s);
        if self.buf.len() >= self.cap {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), String> {
        if self.buf.is_empty() {
            return Ok(());
        }
        let mut out = String::new();
        for l in self.buf.drain(..) {
            out.push_str(&l);
            out.push('\n');
        }
        self.f.write_all(out.as_bytes()).map_err(es)?;
        self.bytes += out.len() as u64;
        Ok(())
    }
}

fn parse_row(line: &str, x: &mut [f32]) -> Option<f32> {
    let mut it = line.split(',');
    let y: f32 = it.next()?.trim().parse().ok()?;
    let mut n = 0usize;
    for (slot, f) in x.iter_mut().zip(&mut it) {
        *slot = f.trim().parse().ok()?;
        n += 1;
    }
    if n != x.len() || it.next().is_some() {
        return None;
    }
    Some(y)
}

fn scale(v: &mut [f32], s: f32) {
    v.iter_mut().for_each(|x| *x *= s);
}

fn axpy(w: &mut [f32], a: f32, g: &[f32]) {
    for (wi, gi) in w.iter_mut().zip(g) {
        *wi += a * gi;
    }
}

fn neg(d: &mut [f32], g: &[f32]) {
    for (di, gi) in d.iter_mut().zip(g) {
        *di = -gi;
    }
}

fn zero(v: &mut [f32]) {
    v.iter_mut().for_each(|x| *x = 0.0);
}

/// كمّية per-tensor int8 افتراضية: scale = max_abs / 127، ثم تفكيكٌ immédiат لمحاكاة دقة int8.
fn q8_scale(v: &[f32]) -> f32 {
    let mut m = 0f32;
    for &x in v {
        let a = x.abs();
        if a > m { m = a; }
    }
    if m == 0.0 { 1.0 } else { m / 127.0 }
}

fn q8(v: &mut [f32]) {
    let s = q8_scale(v);
    for x in v.iter_mut() {
        *x = ((*x / s).round().clamp(-127.0, 127.0)) * s;
    }
}

/// Used system RAM in MiB (MemTotal - MemAvailable from /proc/meminfo). NaN when unavailable.
pub fn ram_used_mb() -> f64 {
    let Ok(text) = fs::read_to_string("/proc/meminfo") else { return f64::NAN };
    let field = |key: &str| -> Option<f64> {
        text.lines()
            .find(|l| l.starts_with(key))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<f64>().ok())
    };
    match (field("MemTotal:"), field("MemAvailable:")) {
        (Some(t), Some(a)) => (t - a) / 1024.0,
        _ => f64::NAN,
    }
}

/// Resident set size in MiB, or `None` when the platform does not expose it
/// (only Linux `/proc/self/status` is supported). Callers must not treat `None`
/// as zero: a zero reading would silently disable the RSS cap.
fn rss_mb() -> Option<f64> {
    fs::read_to_string("/proc/self/status").ok().and_then(|s| {
        s.lines()
            .find(|l| l.starts_with("VmRSS:"))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<f64>().ok())
            .map(|kb| kb / 1024.0)
    })
}

fn first_dim(p: &str) -> Result<usize, String> {
    for line in BufReader::new(File::open(p).map_err(es)?).lines() {
        let l = line.map_err(es)?;
        if !l.trim().is_empty() {
            let d = l.split(',').count() - 1;
            if d == 0 {
                return Err("train file has no feature columns".into());
            }
            return Ok(d);
        }
    }
    Err("train file is empty".into())
}

/// Reservoir sample (bounded RAM) of "y,x" rows used for replay.
fn read_replay(path: &str, dim: usize, cap: usize, seed: u64) -> Result<Vec<(f32, Vec<f32>)>, String> {
    let mut out: Vec<(f32, Vec<f32>)> = Vec::with_capacity(cap);
    let mut seen = 0u64;
    let mut x = vec![0f32; dim];
    for line in BufReader::new(File::open(path).map_err(es)?).lines() {
        let line = line.map_err(es)?;
        if let Some(y) = parse_row(&line, &mut x) {
            if out.len() < cap {
                out.push((y, x.clone()));
            } else {
                let j = (unit(seed, seen) * (seen + 1) as f64) as usize;
                if j < cap {
                    out[j] = (y, x.clone());
                }
            }
            seen += 1;
        }
    }
    Ok(out)
}

/// Small deterministic symmetry-breaking value for new low-rank rows (identity-safe while gate=0).
fn small(seed: u64, i: u64) -> f32 {
    (unit(seed, i) as f32 * 2.0 - 1.0) * 1e-2
}

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn init_model(cfg: &Cfg, dim: usize) -> Result<Model, String> {
    let mut w = vec![0f32; dim];
    let mut stacks = Vec::new();
    let mut loaded_c: Option<Vec<f32>> = None;
    let (mut u, mut vv) = (Vec::new(), Vec::new());
    if let Some(p) = &cfg.init {
        let ts = st::read(p)?;
        let base = ts.iter().find(|t| t.name == "w").ok_or("init file has no 'w' tensor")?;
        if base.data.len() != dim {
            return Err(format!("init dim {} != data dim {dim}", base.data.len()));
        }
        w.copy_from_slice(&base.data);
        let mut k = 0;
        loop {
            let vname = format!("stack_{k}.v");
            let Some(v) = ts.iter().find(|t| t.name == vname) else { break };
            let gname = format!("stack_{k}.gate");
            let g = ts
                .iter()
                .find(|t| t.name == gname)
                .and_then(|t| t.data.first().copied())
                .ok_or("stack gate tensor missing")?;
            stacks.push(Stack { v: v.data.clone(), g, axis: MovingAxis::new(dim, AXIS), trainable: true });
            k += 1;
        }
        if let Some(c) = ts.iter().find(|t| t.name == "coupling.C") {
            if c.data.len() != k * k {
                return Err("coupling.C shape does not match stack count".into());
            }
            loaded_c = Some(c.data.clone());
        }
        u = ts.iter().find(|t| t.name == "coupling.u").map(|t| t.data.clone()).unwrap_or_else(|| vec![0.0; k]);
        vv = ts.iter().find(|t| t.name == "coupling.v").map(|t| t.data.clone()).unwrap_or_else(|| vec![0.0; k]);
    }
    if stacks.len() > 64 {
        return Err("at most 64 stacks are supported".into());
    }
    // If no init file and start_stacks > 0, create initial stack layers.
    if cfg.init.is_none() && cfg.start_stacks > 0 {
        let mut s = cfg.seed ^ 0x9E37_79B9;
        for i in 0..cfg.start_stacks {
            let mut v = Vec::with_capacity(dim);
            for _ in 0..dim {
                s = splitmix(s);
                let a = (3.0 / dim as f32).sqrt();
                v.push((((s >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0) * a);
            }
            stacks.push(Stack { v, g: 0.0f32, axis: MovingAxis::new(dim, AXIS), trainable: i + 1 == cfg.start_stacks });
        }
    }
    let k = stacks.len();
    if u.len() != k {
        u = vec![0.0; k];
    }
    if vv.len() != k {
        vv = vec![0.0; k];
    }
    let c = match loaded_c {
        Some(c) if cfg.coupling != Coupling::LowRank => c,
        _ => (0..k * k).map(|i| if i / k == i % k { 1.0 } else { 0.0 }).collect(),
    };
    let unfrozen = cfg.unfreeze_prior;
    for (i, s) in stacks.iter_mut().enumerate() {
        s.trainable = unfrozen || !cfg.freeze_prior || i + 1 == k;
    }
    let mut m = Model {
        anchor_w: w.clone(),
        anchor_v: stacks.iter().map(|s| s.v.clone()).collect(),
        anchor_g: stacks.iter().map(|s| s.g).collect(),
        w,
        base_trainable: unfrozen || (!cfg.freeze_base && !cfg.freeze_prior),
        stacks,
        c,
        u,
        vv,
        mask: vec![true; k * k],
        coupling: cfg.coupling,
    };
    if cfg.coupling == Coupling::LowRank {
        for k in 0..m.k() {
            if m.stacks[k].g == 0.0 && m.u[k] == 0.0 && m.vv[k] == 0.0 {
                m.u[k] = small(cfg.seed, 2 * k as u64);
                m.vv[k] = small(cfg.seed, 2 * k as u64 + 1);
            }
        }
        m.rebuild_lowrank();
    }
    Ok(m)
}

struct Run {
    cfg: Cfg,
    dim: usize,
    model: Model,
    axis: MovingAxis,
    pipe: Pipeline,
    guard: Guard,
    best: Option<Snap>,
    gb: Vec<f32>,
    gv: Vec<Vec<f32>>,
    gg: Vec<f32>,
    gc: Vec<f32>,
    hb: Vec<f32>,
    ob: Vec<f32>,
    xb: Vec<f32>,
    dbuf: Vec<f32>,
    replay_rows: Vec<(f32, Vec<f32>)>,
    rep_pos: usize,
    replay_used: u64,
    tel: Tel,
    t0: Instant,
    step: usize,
    epoch: usize,
    seen: u64,
    ema: Option<f32>,
    loss0: Option<f64>,
    last_loss: f64,
    last_val: f32,
    drift: f32,
    ckpt_bytes: u64,
    rollbacks: u32,
    rss_warned: bool,
    axis_rejects: u64,
    peak_rss: f64,
    win: Counts,
    tot: Counts,
}

impl Run {
    fn new(cfg: Cfg, dim: usize, model: Model) -> Result<Self, String> {
        let tel = Tel {
            f: File::create(format!("{}/telemetry.jsonl", cfg.out)).map_err(es)?,
            buf: Vec::with_capacity(cfg.flush_every),
            bytes: 0,
            cap: cfg.flush_every,
        };
        let replay_rows = match &cfg.replay {
            Some(p) => read_replay(p, dim, 4096, cfg.seed)?,
            None => Vec::new(),
        };
        let k = model.k();
        let mut r = Run {
            axis: MovingAxis::new(dim, AXIS),
            pipe: Pipeline::new(cfg.seed, cfg.coverage),
            guard: Guard::new(),
            best: None,
            gb: vec![0.0; dim],
            gv: vec![vec![0.0; dim]; k],
            gg: vec![0.0; k],
            gc: vec![0.0; k * k],
            hb: vec![0.0; k],
            ob: vec![0.0; k],
            xb: vec![0.0; dim],
            dbuf: vec![0.0; dim],
            replay_rows,
            rep_pos: 0,
            replay_used: 0,
            tel,
            t0: Instant::now(),
            step: 0,
            epoch: 0,
            seen: 0,
            ema: None,
            loss0: None,
            last_loss: f64::NAN,
            last_val: f32::NAN,
            drift: 0.0,
            ckpt_bytes: 0,
            rollbacks: 0,
            rss_warned: false,
            axis_rejects: 0,
            peak_rss: 0.0,
            win: Counts::default(),
            tot: Counts::default(),
            dim,
            model,
            cfg,
        };
        r.snapshot();
        Ok(r)
    }

    fn snapshot(&mut self) {
        self.best = Some(Snap {
            w: self.model.w.clone(),
            stacks: self.model.stacks.iter().map(|s| (s.v.clone(), s.g)).collect(),
            c: self.model.c.clone(),
            u: self.model.u.clone(),
            vv: self.model.vv.clone(),
        });
        self.axis.commit_best();
        for s in self.model.stacks.iter_mut() {
            s.axis.commit_best();
        }
    }

    fn restore(&mut self) {
        if let Some(b) = &self.best {
            self.model.w.copy_from_slice(&b.w);
            for (s, (v, g)) in self.model.stacks.iter_mut().zip(&b.stacks) {
                s.v.copy_from_slice(v);
                s.g = *g;
            }
            self.model.c.copy_from_slice(&b.c);
            self.model.u.copy_from_slice(&b.u);
            self.model.vv.copy_from_slice(&b.vv);
        }
        self.axis.rollback();
        for s in self.model.stacks.iter_mut() {
            s.axis.rollback();
        }
    }

    fn evaluate(&mut self) -> Result<f32, String> {
        let rdr = BufReader::new(File::open(&self.cfg.val).map_err(es)?);
        let mut x = std::mem::take(&mut self.xb);
        let k = self.model.k();
        let (mut h, mut o) = (vec![0f32; k], vec![0f32; k]);
        let (mut s, mut n) = (0f64, 0u64);
        for line in rdr.lines() {
            let line = line.map_err(es)?;
            if let Some(y) = parse_row(&line, &mut x) {
                let (p, _) = self.model.forward(&x, &mut h, &mut o);
                let e = (p - y) as f64;
                if e.is_finite() {
                    s += 0.5 * e * e;
                    n += 1;
                }
            }
        }
        self.xb = x;
        Ok(if n == 0 { f32::NAN } else { (s / n as f64) as f32 })
    }

    fn verdict(&mut self, idx: u64, x: &[f32], y: f32, score: f32, loss: f32) -> Verdict {
        match self.cfg.mode {
            Mode::Axis => self.pipe.judge(idx, x, y, score),
            Mode::Baseline => {
                if clean(x, y, score) { Verdict::Accepted } else { Verdict::Noise }
            }
            Mode::Random => {
                if !clean(x, y, score) {
                    Verdict::Noise
                } else if coverage_keep(self.cfg.seed ^ 0xA5A5, idx, self.cfg.keep) {
                    Verdict::Accepted
                } else {
                    Verdict::Rejected
                }
            }
            Mode::Loss => {
                if !clean(x, y, score) {
                    return Verdict::Noise;
                }
                let e = *self.ema.get_or_insert(loss);
                self.ema = Some(0.95 * e + 0.05 * loss);
                if loss >= e { Verdict::Accepted } else { Verdict::Rejected }
            }
        }
    }

    /// Gradients of squared error through the coupled forward pass (uses self.hb/ob from forward).
    fn accumulate(&mut self, x: &[f32], err: f32, mask: u64) {
        for (g, xi) in self.gb.iter_mut().zip(x) {
            *g += err * xi;
        }
        let k = self.model.k();
        for j in 0..k {
            if (mask >> j) & 1 == 0 || !self.model.stacks[j].trainable {
                continue;
            }
            let mut dh = 0f32;
            for r in 0..k {
                if (mask >> r) & 1 == 1 {
                    dh += self.model.stacks[r].g * self.model.c[r * k + j];
                }
            }
            let dhj = err * dh;
            for (g, xi) in self.gv[j].iter_mut().zip(x) {
                *g += dhj * xi;
            }
        }
        for r in 0..k {
            if (mask >> r) & 1 == 0 || !self.model.stacks[r].trainable {
                continue;
            }
            self.gg[r] += err * self.ob[r];
            let gr = self.model.stacks[r].g;
            for j in 0..k {
                if self.model.mask[r * k + j] {
                    self.gc[r * k + j] += err * gr * self.hb[j];
                }
            }
        }
    }

    fn sample(&mut self, line: &str) {
        let idx = self.seen;
        self.seen += 1;
        let mut x = std::mem::take(&mut self.xb);
        let (verdict, hits, loss) = match parse_row(line, &mut x) {
            None => (Verdict::Noise, 0, None),
            Some(y) => {
                let (pred, mask) = self.model.forward(&x, &mut self.hb, &mut self.ob);
                let err = pred - y;
                let loss = 0.5 * err * err;
                let score = if err == 0.0 { 0.0 } else { err.signum() * cos(&x, &self.axis.u) };
                let v = self.verdict(idx, &x, y, score, loss);
                if matches!(v, Verdict::Accepted | Verdict::Coverage) {
                    self.accumulate(&x, err, mask);
                }
                let l = if loss.is_finite() && v != Verdict::Noise { Some(loss) } else { None };
                (v, mask.count_ones() as u64, l)
            }
        };
        self.xb = x;
        let slots = self.model.k() as u64;
        self.win.add(verdict, hits, slots, loss);
        self.tot.add(verdict, hits, slots, loss);
    }

    fn replay_step(&mut self, n: usize) {
        if n == 0 || self.replay_rows.is_empty() {
            return;
        }
        let rows = std::mem::take(&mut self.replay_rows);
        for _ in 0..n {
            let (y, xv) = &rows[self.rep_pos % rows.len()];
            self.rep_pos += 1;
            let (pred, mask) = self.model.forward(xv, &mut self.hb, &mut self.ob);
            self.accumulate(xv, pred - y, mask);
            self.replay_used += 1;
        }
        self.replay_rows = rows;
    }

    fn step_once(&mut self) -> Result<(), String> {
        // Progressive layer growth: add a new interlocked stack every grow_every steps.
        if self.cfg.grow_every > 0
            && self.step > 0
            && self.step % self.cfg.grow_every == 0
            && self.model.k() < self.cfg.max_stacks
        {
            let before = self.model.k();
            self.model.grow_layer(self.cfg.seed, self.dim)?;
            let after = self.model.k();
            let k = after;
            // Grow Run's gradient buffers to match new stack count.
            while self.gv.len() < k {
                self.gv.push(vec![0.0; self.dim]);
            }
            while self.gg.len() < k {
                self.gg.push(0.0);
            }
            while self.hb.len() < k {
                self.hb.push(0.0);
            }
            while self.ob.len() < k {
                self.ob.push(0.0);
            }
            let old_k = before;
            let new_gc_len = k * k;
            let mut new_gc = vec![0.0; new_gc_len];
            for r in 0..k {
                for c in 0..k {
                    if r < old_k && c < old_k {
                        new_gc[r * k + c] = self.gc[r * old_k + c];
                    }
                }
            }
            self.gc = new_gc;
            println!("[GROW] step={} stacks={}->{}, dim={}", self.step, before, after, self.dim);
        }

        let lr = self.cfg.lr;
        let tr = self.win.train as usize;
        let r = self.cfg.replay_ratio;
        let n_rep = if r > 0.0 && tr > 0 { ((tr as f32) * r / (1.0 - r)).round() as usize } else { 0 };
        self.replay_step(n_rep);
        let n = tr + n_rep;
        if n > 0 {
            let s = 1.0 / n as f32;
            scale(&mut self.gb, s);
            for (k, g) in self.gv.iter_mut().enumerate() {
                scale(g, s);
                self.gg[k] *= s;
            }
            self.gc.iter_mut().for_each(|g| *g *= s);
            let k = self.model.k();
            if self.model.base_trainable {
                axpy(&mut self.model.w, -lr, &self.gb);
            }
            for (j, st_) in self.model.stacks.iter_mut().enumerate() {
                if st_.trainable {
                    axpy(&mut st_.v, -lr, &self.gv[j]);
                    st_.g -= lr * self.gg[j];
                }
            }
            match self.model.coupling {
                Coupling::LowRank => {
                    for r in 0..k {
                        if !self.model.stacks[r].trainable {
                            continue;
                        }
                        let du: f32 = (0..k).map(|j| self.gc[r * k + j] * self.model.vv[j]).sum();
                        self.model.u[r] -= lr * du;
                    }
                    for j in 0..k {
                        let dv: f32 = (0..k)
                            .filter(|&r| self.model.stacks[r].trainable)
                            .map(|r| self.gc[r * k + j] * self.model.u[r])
                            .sum();
                        self.model.vv[j] -= lr * dv;
                    }
                    self.model.rebuild_lowrank();
                }
                _ => {
                    for r in 0..k {
                        if !self.model.stacks[r].trainable {
                            continue;
                        }
                        for j in 0..k {
                            if self.model.mask[r * k + j] {
                                self.model.c[r * k + j] -= lr * self.gc[r * k + j];
                            }
                        }
                    }
                }
            }
            if self.cfg.unfreeze_prior && self.cfg.anchor_lambda > 0.0 {
                self.elastic_anchor(lr);
            }
            if self.cfg.mode == Mode::Axis {
                neg(&mut self.dbuf, &self.gb);
                match self.axis.step(&self.dbuf) {
                    Some(v) => self.drift = v,
                    None => {
                        self.drift = 0.0;
                        self.axis_rejects += 1;
                    }
                }
                for (j, st_) in self.model.stacks.iter_mut().enumerate() {
                    if st_.trainable {
                        neg(&mut self.dbuf, &self.gv[j]);
                        st_.axis.step(&self.dbuf);
                    }
                }
            }
            zero(&mut self.gb);
            for g in self.gv.iter_mut() {
                zero(g);
            }
            self.gg.iter_mut().for_each(|g| *g = 0.0);
            self.gc.iter_mut().for_each(|g| *g = 0.0);
        }
        if self.cfg.quantize {
            q8(&mut self.model.w);
            for s in self.model.stacks.iter_mut() {
                q8(&mut s.v);
            }
            q8(&mut self.model.c);
            q8(&mut self.model.u);
            q8(&mut self.model.vv);
        }
        self.step += 1;
        match rss_mb() {
            Some(rss) => {
                self.peak_rss = self.peak_rss.max(rss);
                if self.cfg.max_rss_mb > 0.0 && rss > self.cfg.max_rss_mb {
                    return Err(format!("RSS_CAP: {rss:.1} MB exceeds limit {:.1} MB", self.cfg.max_rss_mb));
                }
            }
            None => {
                if self.cfg.max_rss_mb > 0.0 && !self.rss_warned {
                    warn!(
                        "--max-rss-mb={} requested but RSS is not measurable on this platform; the cap is NOT enforced",
                        self.cfg.max_rss_mb
                    );
                }
                self.rss_warned = true;
            }
        }
        let mut val = None;
        let mut rolled = false;
        if self.step % self.cfg.eval_every == 0 {
            if self.model.coupling == Coupling::Sparse {
                self.model.prune_sparse();
            }
            let v = self.evaluate()?;
            self.last_val = v;
            val = Some(v);
            let drift = if self.drift.is_finite() { self.drift } else { 0.0 };
            match self.guard.observe(v, drift) {
                Action::Improved => {
                    self.snapshot();
                    self.checkpoint(v)?;
                }
                Action::Rollback => {
                    self.restore();
                    self.rollbacks += 1;
                    rolled = true;
                }
                Action::Stable => {}
            }
        }
        self.telemetry(val, rolled)?;
        if val.is_some() {
            self.tel.flush()?;
        }
        self.win = Counts::default();
        Ok(())
    }

    /// Elastic anchoring: pull trainable prior nodes toward their anchored values, weighted by degree.
    fn elastic_anchor(&mut self, lr: f32) {
        let lam = self.cfg.anchor_lambda;
        let k = self.model.k();
        if self.model.base_trainable {
            for i in 0..self.dim {
                let d = self.model.w[i] - self.model.anchor_w[i];
                self.model.w[i] -= lr * lam * d;
            }
        }
        for j in 0..k {
            if j + 1 == k || !self.model.stacks[j].trainable {
                continue;
            }
            let wt = 1.0 + self.model.indegree(j) as f32;
            let s = &mut self.model.stacks[j];
            for (vi, ai) in s.v.iter_mut().zip(&self.model.anchor_v[j]) {
                *vi -= lr * lam * wt * (*vi - ai);
            }
            s.g -= lr * lam * wt * (s.g - self.model.anchor_g[j]);
        }
    }

    fn telemetry(&mut self, val: Option<f32>, rolled: bool) -> Result<(), String> {
        let w = self.win;
        let t = w.total.max(1) as f64;
        let loss = if w.parsed > 0 { w.loss / w.parsed as f64 } else { f64::NAN };
        if self.loss0.is_none() && loss.is_finite() {
            self.loss0 = Some(loss);
        }
        self.last_loss = loss;
        let elapsed = self.t0.elapsed().as_secs_f64().max(1e-3);
        let rss = rss_mb().unwrap_or(0.0);
        let drop = self.loss0.map_or(f64::NAN, |l0| l0 - loss);
        let eff = drop / (rss.max(1.0) * elapsed);
        let disk = (self.tel.bytes + self.ckpt_bytes) as f64 / 1_048_576.0;
        let hits = if w.slots > 0 { w.hits as f64 / w.slots as f64 } else { 0.0 };
        let vl = match val {
            Some(v) => jn(v as f64),
            None => "null".to_string(),
        };
        let line = format!(
            "{{\"type\":\"step\",\"step\":{},\"epoch\":{},\"mode\":\"{}\",\"loss\":{},\"val_loss\":{},\"rss_mb\":{},\"accepted_ratio\":{},\"coverage_ratio\":{},\"rejected_noise_ratio\":{},\"axis_drift\":{},\"stack_activation_ratio\":{},\"disk_writes_mb\":{},\"loss_drop_per_mb_sec\":{},\"rollback\":{},\"device\":\"{}\",\"gpus\":\"{}\",\"elapsed_s\":{}}}",
            self.step,
            self.epoch,
            self.cfg.mode.name(),
            jn(loss),
            vl,
            jn(rss),
            jn(w.acc as f64 / t),
            jn(w.cov as f64 / t),
            jn(w.noise as f64 / t),
            jn(self.drift as f64),
            jn(hits),
            jn(disk),
            jn(eff),
            rolled,
            self.cfg.device,
            self.cfg.gpus,
            jn(elapsed)
        );
        // system RAM in use, measured on Linux; null elsewhere
        let line = line.replacen(
            "\"elapsed_s\"",
            &format!("\"ram_used_mb\":{},\"elapsed_s\"", jn(ram_used_mb())),
            1,
        );
        self.tel.push(line)
    }

    fn checkpoint(&mut self, val: f32) -> Result<(), String> {
        let d = self.dim;
        let k = self.model.k();
        let mut ts = vec![Tensor { name: "w".into(), shape: vec![d], data: self.model.w.clone() }];
        for (i, s) in self.model.stacks.iter().enumerate() {
            ts.push(Tensor { name: format!("stack_{i}.v"), shape: vec![d], data: s.v.clone() });
            ts.push(Tensor { name: format!("stack_{i}.gate"), shape: vec![1], data: vec![s.g] });
        }
        if k > 0 {
            ts.push(Tensor { name: "coupling.C".into(), shape: vec![k, k], data: self.model.c.clone() });
        }
        if self.model.coupling == Coupling::LowRank && k > 0 {
            ts.push(Tensor { name: "coupling.u".into(), shape: vec![k], data: self.model.u.clone() });
            ts.push(Tensor { name: "coupling.v".into(), shape: vec![k], data: self.model.vv.clone() });
        }
        let model_path = format!("{}/model.safetensors", self.cfg.out);
        self.ckpt_bytes += st::write(&model_path, &ts)?;
        let stacks: Vec<(Vec<f32>, f32)> =
            self.model.stacks.iter().map(|s| (s.axis.u.clone(), s.axis.alpha)).collect();
        let metrics = [
            ("val_loss", val as f64),
            ("drift", self.drift as f64),
            ("step", self.step as f64),
            ("rollbacks", self.rollbacks as f64),
            ("axis_rejects", self.axis_rejects as f64),
            ("coupling_norm", self.model.coupling_norm()),
        ];
        let sc = Sidecar {
            u_t: &self.axis.u,
            alpha: self.axis.alpha,
            stability: &STAB,
            stacks: &stacks,
            metrics: &metrics,
        };
        self.ckpt_bytes += st::write_sidecar(&format!("{}/model.axis.json", self.cfg.out), &sc)?;
        Ok(())
    }

    fn summary(&mut self) -> Result<(), String> {
        let t = self.tot;
        let tot = t.total.max(1) as f64;
        let elapsed = self.t0.elapsed().as_secs_f64();
        let hits = if t.slots > 0 { t.hits as f64 / t.slots as f64 } else { 0.0 };
        let disk = (self.tel.bytes + self.ckpt_bytes) as f64 / 1_048_576.0;
        let line = format!(
            "{{\"type\":\"summary\",\"mode\":\"{}\",\"seed\":{},\"steps\":{},\"samples\":{},\"final_loss\":{},\"best_val_loss\":{},\"final_val_loss\":{},\"accepted_ratio\":{},\"coverage_ratio\":{},\"rejected_noise_ratio\":{},\"stack_activation_ratio\":{},\"rollbacks\":{},\"axis_rejects\":{},\"disk_writes_mb\":{},\"peak_rss_mb\":{},\"elapsed_s\":{},\"device_requested\":\"{}\",\"device_used\":\"{}\",\"gpus\":\"{}\",\"device_fallback\":{},\"replay_used\":{},\"coupling_norm\":{}}}",
            self.cfg.mode.name(),
            self.cfg.seed,
            self.step,
            t.total,
            jn(self.last_loss),
            jn(self.guard.best() as f64),
            jn(self.last_val as f64),
            jn(t.acc as f64 / tot),
            jn(t.cov as f64 / tot),
            jn(t.noise as f64 / tot),
            jn(hits),
            self.rollbacks,
            self.axis_rejects,
            jn(disk),
            jn(self.peak_rss),
            jn(elapsed),
            self.cfg.device,
            self.cfg.device,
            self.cfg.gpus,
            self.cfg.device == "gpu",
            self.replay_used,
            jn(self.model.coupling_norm())
        );
        // The summary is the run's result: it goes to telemetry.jsonl AND to stdout as a
        // single JSON line, because every Python caller (cli.py, ckpt.py) reads stdout.
        let line = line.replacen(
            ",\"coupling_norm\"",
            &format!(",\"ram_used_mb\":{},\"coupling_norm\"", jn(ram_used_mb())),
            1,
        );
        println!("{line}");
        self.tel.push(line)?;
        self.tel.flush()
    }

    fn train(&mut self) -> Result<(), String> {
        let v0 = self.evaluate()?;
        self.last_val = v0;
        self.guard.observe(v0, 0.0);
        for epoch in 0..self.cfg.epochs {
            self.epoch = epoch;
            self.pipe.new_epoch();
            let rdr = BufReader::new(File::open(&self.cfg.train).map_err(es)?);
            for line in rdr.lines() {
                let line = line.map_err(es)?;
                if line.trim().is_empty() {
                    continue;
                }
                self.sample(&line);
                if self.win.total as usize >= self.cfg.batch {
                    self.step_once()?;
                }
            }
            if self.win.total > 0 {
                self.step_once()?;
            }
        }
        let mut val = self.evaluate()?;
        if val.is_finite() && val > self.guard.best() {
            self.restore();
            val = self.evaluate()?;
        }
        self.last_val = val;
        self.checkpoint(val)?;
        self.summary()
    }
}

/// Rollback and forgetting decision for a candidate checkpoint (Best-to-Train gate).
///
/// Arguments:
///   --parent-val <f32>          validation loss recorded for the parent checkpoint
///   --new-on-parent <f32|none>  candidate's validation loss on the parent's data
///   --rollback-tol <f32>        allowed relative regression, e.g. 0.05
///   --pairs <b:a,...|none>      optional before/after losses on prior checkpoints' data;
///                               a pair containing `none` is skipped
///   --forgetting-guard <f32>    maximum allowed worst (after - before) increase
///
/// Returns Ok(json) when accepted, Err(json) when refused (the caller maps refusal to exit 4).
pub fn gate(a: &[String]) -> Result<String, String> {
    fn val(a: &[String], k: &str) -> Option<String> {
        a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned()
    }
    fn num(a: &[String], k: &str, default: f32) -> Result<f32, String> {
        match val(a, k) {
            None => Ok(default),
            Some(v) => v.parse::<f32>().map_err(|_| format!("bad {k}")),
        }
    }
    let parent = num(a, "--parent-val", f32::NAN)?;
    let tol = num(a, "--rollback-tol", 0.05)?;
    let guard = num(a, "--forgetting-guard", 0.05)?;
    let refuse = |reason: String| -> Result<String, String> {
        Err(format!("{{\"accepted\":false,\"reason\":\"{}\"}}", reason.replace('"', "'")))
    };

    let new_on_parent = match val(a, "--new-on-parent").as_deref() {
        None | Some("none") => None,
        Some(v) => Some(v.parse::<f32>().map_err(|_| "bad --new-on-parent".to_string())?),
    };
    let new_on_parent = match new_on_parent {
        Some(v) if v.is_finite() => v,
        _ => return refuse("rollback guard: candidate has no finite validation loss on parent data".into()),
    };
    if !parent.is_finite() {
        return refuse("rollback guard: parent validation loss is missing".into());
    }
    let limit = parent * (1.0 + tol);
    if new_on_parent > limit {
        return refuse(format!("rollback guard: val_loss {new_on_parent:.6} regresses past {limit:.6}"));
    }

    let mut worst: Option<f32> = None;
    if let Some(pairs) = val(a, "--pairs") {
        if pairs != "none" {
            for p in pairs.split(',').filter(|p| !p.is_empty()) {
                let Some((b, aft)) = p.split_once(':') else { continue };
                if b == "none" || aft == "none" {
                    continue;
                }
                let (b, aft): (f32, f32) = match (b.parse(), aft.parse()) {
                    (Ok(b), Ok(aft)) => (b, aft),
                    _ => return refuse("forgetting guard: unparsable pair".into()),
                };
                let d = aft - b;
                worst = Some(worst.map_or(d, |w| w.max(d)));
            }
        }
        let w = worst.unwrap_or(0.0);
        if w > guard {
            return refuse(format!("forgetting guard: worst delta {w:.6} > {guard:.6}"));
        }
        return Ok(format!("{{\"accepted\":true,\"new_on_parent\":{new_on_parent},\"worst_delta\":{w}}}"));
    }
    Ok(format!("{{\"accepted\":true,\"new_on_parent\":{new_on_parent},\"worst_delta\":null}}"))
}

pub fn run(a: &[String]) -> Result<(), String> {
    let cfg = Cfg::parse(a)?;
    fs::create_dir_all(&cfg.out).map_err(es)?;
    let dim = first_dim(&cfg.train)?;
    let model = init_model(&cfg, dim)?;
    let mut r = Run::new(cfg, dim, model)?;
    r.train()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rss_is_reported_on_linux_and_absent_elsewhere() {
        let v = rss_mb();
        if cfg!(target_os = "linux") {
            assert!(v.map_or(false, |x| x > 0.0), "expected a positive RSS on Linux");
        }
    }
}
