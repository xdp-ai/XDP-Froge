use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};

fn es<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

pub const STAB: [(&str, f64); 4] = [("damping", 0.9), ("clip", 1.0), ("min_cos", 0.0), ("decay", 0.5)];

#[derive(Clone, Debug)]
pub struct Tensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone)]
enum J {
    S(String),
    N(f64),
    A(Vec<J>),
    O(Vec<(String, J)>),
}

struct P<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> P<'a> {
    fn ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.ws();
        self.b.get(self.i).copied()
    }

    fn expect(&mut self, c: u8) -> Result<(), String> {
        if self.peek() == Some(c) {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("expected '{}' at byte {}", c as char, self.i))
        }
    }

    fn val(&mut self) -> Result<J, String> {
        match self.peek() {
            Some(b'{') => {
                self.i += 1;
                let mut items = Vec::new();
                if self.peek() == Some(b'}') {
                    self.i += 1;
                    return Ok(J::O(items));
                }
                loop {
                    let k = match self.val()? {
                        J::S(s) => s,
                        _ => return Err("object key must be a string".into()),
                    };
                    self.expect(b':')?;
                    let v = self.val()?;
                    items.push((k, v));
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(J::O(items));
                        }
                        _ => return Err(format!("bad object at byte {}", self.i)),
                    }
                }
            }
            Some(b'[') => {
                self.i += 1;
                let mut items = Vec::new();
                if self.peek() == Some(b']') {
                    self.i += 1;
                    return Ok(J::A(items));
                }
                loop {
                    items.push(self.val()?);
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(J::A(items));
                        }
                        _ => return Err(format!("bad array at byte {}", self.i)),
                    }
                }
            }
            Some(b'"') => {
                self.i += 1;
                let s = self.i;
                while self.i < self.b.len() && self.b[self.i] != b'"' {
                    self.i += 1;
                }
                if self.i >= self.b.len() {
                    return Err("unterminated string".into());
                }
                let r = String::from_utf8_lossy(&self.b[s..self.i]).into_owned();
                self.i += 1;
                Ok(J::S(r))
            }
            Some(c) if c == b'-' || c.is_ascii_digit() => {
                let s = self.i;
                while self.i < self.b.len()
                    && matches!(self.b[self.i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
                {
                    self.i += 1;
                }
                let t = std::str::from_utf8(&self.b[s..self.i]).map_err(es)?;
                t.parse::<f64>().map(J::N).map_err(es)
            }
            _ => Err(format!("unexpected token at byte {}", self.i)),
        }
    }
}

fn field<'a>(o: &'a [(String, J)], k: &str) -> Option<&'a J> {
    o.iter().find(|(n, _)| n == k).map(|(_, v)| v)
}

fn as_usize(j: &J) -> Option<usize> {
    match j {
        J::N(n) if *n >= 0.0 => Some(*n as usize),
        _ => None,
    }
}

pub fn header(path: &str) -> Result<(u64, Vec<Entry>), String> {
    let mut f = File::open(path).map_err(es)?;
    let mut lb = [0u8; 8];
    f.read_exact(&mut lb).map_err(es)?;
    let hl = u64::from_le_bytes(lb);
    if hl > 100_000_000 {
        return Err("safetensors header too large".into());
    }
    let mut hb = vec![0u8; hl as usize];
    f.read_exact(&mut hb).map_err(es)?;
    let root = P { b: &hb, i: 0 }.val()?;
    let items = match root {
        J::O(v) => v,
        _ => return Err("safetensors header is not an object".into()),
    };
    let mut out = Vec::new();
    for (name, v) in items {
        if name == "__metadata__" {
            continue;
        }
        let fields = match v {
            J::O(f) => f,
            _ => return Err(format!("entry {name} is not an object")),
        };
        let dtype = match field(&fields, "dtype") {
            Some(J::S(s)) => s.clone(),
            _ => return Err(format!("{name}: missing dtype")),
        };
        let shape = match field(&fields, "shape") {
            Some(J::A(a)) => a.iter().map(as_usize).collect::<Option<Vec<_>>>().ok_or("bad shape")?,
            _ => return Err(format!("{name}: missing shape")),
        };
        let (start, end) = match field(&fields, "data_offsets") {
            Some(J::A(a)) if a.len() == 2 => (
                as_usize(&a[0]).ok_or("bad data_offsets")?,
                as_usize(&a[1]).ok_or("bad data_offsets")?,
            ),
            _ => return Err(format!("{name}: missing data_offsets")),
        };
        out.push(Entry { name, dtype, shape, start, end });
    }
    Ok((hl, out))
}

pub fn read(path: &str) -> Result<Vec<Tensor>, String> {
    let (hl, entries) = header(path)?;
    let mut f = File::open(path).map_err(es)?;
    f.seek(SeekFrom::Start(8 + hl)).map_err(es)?;
    let mut body = Vec::new();
    f.read_to_end(&mut body).map_err(es)?;
    let mut out = Vec::with_capacity(entries.len());
    for e in entries {
        if e.dtype != "F32" {
            return Err(format!("unsupported dtype {} for {}", e.dtype, e.name));
        }
        let bytes = body
            .get(e.start..e.end)
            .ok_or_else(|| format!("bad offsets for {}", e.name))?;
        let data = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        out.push(Tensor { name: e.name, shape: e.shape, data });
    }
    Ok(out)
}

pub fn atomic_write(path: &str, bytes: &[u8]) -> Result<u64, String> {
    let tmp = format!("{path}.tmp");
    fs::write(&tmp, bytes).map_err(es)?;
    fs::rename(&tmp, path).map_err(es)?;
    Ok(bytes.len() as u64)
}

pub fn write(path: &str, tensors: &[Tensor]) -> Result<u64, String> {
    let mut entries = Vec::with_capacity(tensors.len());
    let mut off = 0usize;
    for t in tensors {
        let n = t.data.len() * 4;
        let shape = t.shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
        entries.push(format!(
            "\"{}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            t.name,
            shape,
            off,
            off + n
        ));
        off += n;
    }
    let mut header = format!("{{{}}}", entries.join(",")).into_bytes();
    while header.len() % 8 != 0 {
        header.push(b' ');
    }
    let mut buf = Vec::with_capacity(8 + header.len() + off);
    buf.extend_from_slice(&(header.len() as u64).to_le_bytes());
    buf.extend_from_slice(&header);
    for t in tensors {
        for x in &t.data {
            buf.extend_from_slice(&x.to_le_bytes());
        }
    }
    atomic_write(path, &buf)
}

fn fnum(v: f64) -> String {
    if v.is_finite() {
        format!("{v}")
    } else {
        "null".into()
    }
}

fn arr(v: &[f32]) -> String {
    v.iter().map(|x| fnum(*x as f64)).collect::<Vec<_>>().join(",")
}

fn obj(kv: &[(&str, f64)]) -> String {
    kv.iter()
        .map(|(k, v)| format!("\"{k}\":{}", fnum(*v)))
        .collect::<Vec<_>>()
        .join(",")
}

pub struct Sidecar<'a> {
    pub u_t: &'a [f32],
    pub alpha: f32,
    pub stability: &'a [(&'a str, f64)],
    pub stacks: &'a [(Vec<f32>, f32)],
    pub metrics: &'a [(&'a str, f64)],
}

pub fn write_sidecar(path: &str, s: &Sidecar) -> Result<u64, String> {
    let stacks = s
        .stacks
        .iter()
        .map(|(u, a)| format!("{{\"u_stack\":[{}],\"alpha\":{}}}", arr(u), fnum(*a as f64)))
        .collect::<Vec<_>>()
        .join(",");
    let body = format!(
        "{{\"schema\":\"ttb.axis.v1\",\"u_t\":[{}],\"alpha\":{},\"stability\":{{{}}},\"stacks\":[{}],\"metrics\":{{{}}}}}",
        arr(s.u_t),
        fnum(s.alpha as f64),
        obj(s.stability),
        stacks,
        obj(s.metrics)
    );
    atomic_write(path, body.as_bytes())
}

fn splitmix(z: u64) -> u64 {
    let mut z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn stack_count(ts: &[Tensor]) -> usize {
    ts.iter().filter(|t| t.name.starts_with("stack_") && t.name.ends_with(".v")).count()
}

/// Appends `k` identity-safe stacks after any existing ones. New gates start at 0 and the
/// coupling matrix grows with identity rows/cols, so the function is unchanged at expansion.
/// Returns the base dim.
pub fn expand_stacks(base: &mut Vec<Tensor>, k: usize, seed: u64) -> Result<usize, String> {
    let dim = base
        .iter()
        .find(|t| t.name == "w")
        .ok_or("base file has no 'w' tensor")?
        .shape
        .first()
        .copied()
        .ok_or("'w' has no shape")?;
    let n = stack_count(base);
    let total = n + k;
    let mut s = seed ^ 0x9E37_79B9 ^ (n as u64);
    for i in n..total {
        let mut v = Vec::with_capacity(dim);
        for _ in 0..dim {
            s = splitmix(s);
            let a = (3.0 / dim as f32).sqrt();
            v.push((((s >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0) * a);
        }
        base.push(Tensor { name: format!("stack_{i}.v"), shape: vec![dim], data: v });
        base.push(Tensor { name: format!("stack_{i}.gate"), shape: vec![1], data: vec![0.0] });
    }
    if total > 0 {
        let old = base.iter().find(|t| t.name == "coupling.C").map(|t| t.data.clone());
        if let Some(o) = &old {
            if o.len() != n * n {
                return Err("coupling.C shape does not match stack count".into());
            }
        }
        let at = |r: usize, c: usize| -> f32 {
            if r < n && c < n {
                match &old {
                    Some(o) => o[r * n + c],
                    None => (r == c) as u8 as f32,
                }
            } else if r == c {
                1.0
            } else {
                0.0
            }
        };
        let mut data = Vec::with_capacity(total * total);
        for r in 0..total {
            for c in 0..total {
                data.push(at(r, c));
            }
        }
        upsert(base, "coupling.C", vec![total, total], data);
        for name in ["coupling.u", "coupling.v"] {
            if let Some(t) = base.iter_mut().find(|t| t.name == name) {
                t.data.resize(total, 0.0);
                t.shape = vec![total];
            }
        }
    }
    Ok(dim)
}

fn upsert(ts: &mut Vec<Tensor>, name: &str, shape: Vec<usize>, data: Vec<f32>) {
    match ts.iter_mut().find(|t| t.name == name) {
        Some(t) => {
            t.shape = shape;
            t.data = data;
        }
        None => ts.push(Tensor { name: name.to_string(), shape, data }),
    }
}
