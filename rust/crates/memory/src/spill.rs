//! External merge sort with SSD spill.
//!
//! Records are kept in RAM until the budget is reached. When it would be exceeded, the
//! buffer is sorted and written as a run file in the spill directory; the final output is a
//! k-way merge that streams the runs back, so peak RAM is one buffer plus one record per run.
//!
//! Spill files live in `<base>/ttb-spill-<pid>-<nanos>/`. The directory is removed on drop,
//! which covers success, error and panic. A process killed with SIGKILL cannot run drop, so
//! the next run removes spill directories whose owning pid no longer exists.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const SPILL_PREFIX: &str = "ttb-spill-";

fn es<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rec {
    pub key: u64,
    pub idx: u64,
    pub origin: u8,
    pub label: String,
    pub row: String,
}

impl Rec {
    /// Approximate RAM footprint, used to decide when the buffer must spill.
    pub fn est(&self) -> usize {
        64 + self.label.len() + self.row.len()
    }

    fn write<W: Write>(&self, w: &mut W) -> io::Result<u64> {
        w.write_all(&self.key.to_le_bytes())?;
        w.write_all(&self.idx.to_le_bytes())?;
        w.write_all(&[self.origin])?;
        w.write_all(&(self.label.len() as u32).to_le_bytes())?;
        w.write_all(&(self.row.len() as u32).to_le_bytes())?;
        w.write_all(self.label.as_bytes())?;
        w.write_all(self.row.as_bytes())?;
        Ok((25 + self.label.len() + self.row.len()) as u64)
    }

    fn read<R: Read>(r: &mut R) -> io::Result<Option<Rec>> {
        let mut key = [0u8; 8];
        match r.read_exact(&mut key) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(e),
        }
        let mut idx = [0u8; 8];
        r.read_exact(&mut idx)?;
        let mut origin = [0u8; 1];
        r.read_exact(&mut origin)?;
        let mut ll = [0u8; 4];
        r.read_exact(&mut ll)?;
        let mut rl = [0u8; 4];
        r.read_exact(&mut rl)?;
        let mut label = vec![0u8; u32::from_le_bytes(ll) as usize];
        r.read_exact(&mut label)?;
        let mut row = vec![0u8; u32::from_le_bytes(rl) as usize];
        r.read_exact(&mut row)?;
        let bad = |e: std::string::FromUtf8Error| io::Error::new(io::ErrorKind::InvalidData, e);
        Ok(Some(Rec {
            key: u64::from_le_bytes(key),
            idx: u64::from_le_bytes(idx),
            origin: origin[0],
            label: String::from_utf8(label).map_err(bad)?,
            row: String::from_utf8(row).map_err(bad)?,
        }))
    }
}

pub struct SpillDir {
    pub path: PathBuf,
    /// Bytes written to run files. Stays 0 when everything fits in the RAM budget.
    pub bytes: u64,
    seq: u64,
}

impl SpillDir {
    pub fn create(base: &Path) -> Result<Self, String> {
        fs::create_dir_all(base).map_err(es)?;
        clean_stale(base);
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let path = base.join(format!("{SPILL_PREFIX}{}-{nanos}", std::process::id()));
        fs::create_dir_all(&path).map_err(es)?;
        Ok(SpillDir { path, bytes: 0, seq: 0 })
    }

    fn next_file(&mut self) -> PathBuf {
        self.seq += 1;
        self.path.join(format!("run-{}.bin", self.seq))
    }
}

impl Drop for SpillDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Removes spill directories left behind by processes that no longer exist (Linux only).
fn clean_stale(base: &Path) {
    if !Path::new("/proc").exists() {
        return;
    }
    let Ok(entries) = fs::read_dir(base) else { return };
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix(SPILL_PREFIX) else { continue };
        let Some(pid) = rest.split('-').next().and_then(|p| p.parse::<u32>().ok()) else { continue };
        if pid != std::process::id() && !Path::new(&format!("/proc/{pid}")).exists() {
            let _ = fs::remove_dir_all(e.path());
        }
    }
}

/// A lazily produced stream of records.
pub type Source = Box<dyn Iterator<Item = Result<Rec, String>>>;

/// Sorts `input` by `less`, spilling sorted runs to disk when the RAM budget is exceeded.
/// `budget == 0` means unlimited (never spills).
pub fn sort_by<F>(input: Source, budget: usize, spill: &mut SpillDir, less: F) -> Result<Source, String>
where
    F: Fn(&Rec, &Rec) -> Ordering + Copy + 'static,
{
    let mut buf: Vec<Rec> = Vec::new();
    let mut buf_bytes = 0usize;
    let mut runs: Vec<PathBuf> = Vec::new();
    for item in input {
        let rec = item?;
        if budget > 0 && !buf.is_empty() && buf_bytes + rec.est() > budget {
            runs.push(flush_run(&mut buf, spill, less)?);
            buf_bytes = 0;
        }
        buf_bytes += rec.est();
        buf.push(rec);
    }
    if runs.is_empty() {
        buf.sort_by(|a, b| less(a, b));
        return Ok(Box::new(buf.into_iter().map(Ok)));
    }
    runs.push(flush_run(&mut buf, spill, less)?);
    Ok(Box::new(Merge::new(runs, less)?))
}

fn flush_run<F>(buf: &mut Vec<Rec>, spill: &mut SpillDir, less: F) -> Result<PathBuf, String>
where
    F: Fn(&Rec, &Rec) -> Ordering,
{
    buf.sort_by(|a, b| less(a, b));
    let path = spill.next_file();
    let mut w = BufWriter::new(File::create(&path).map_err(es)?);
    let mut n = 0u64;
    for r in buf.iter() {
        n += r.write(&mut w).map_err(es)?;
    }
    w.flush().map_err(es)?;
    drop(w);
    spill.bytes += n;
    buf.clear();
    Ok(path)
}

struct Head<F> {
    rec: Rec,
    run: usize,
    less: F,
}

impl<F: Fn(&Rec, &Rec) -> Ordering> PartialEq for Head<F> {
    fn eq(&self, other: &Self) -> bool {
        (self.less)(&self.rec, &other.rec) == Ordering::Equal
    }
}
impl<F: Fn(&Rec, &Rec) -> Ordering> Eq for Head<F> {}
impl<F: Fn(&Rec, &Rec) -> Ordering> PartialOrd for Head<F> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl<F: Fn(&Rec, &Rec) -> Ordering> Ord for Head<F> {
    // Reversed: BinaryHeap is a max-heap and we want the smallest record first.
    fn cmp(&self, other: &Self) -> Ordering {
        (self.less)(&other.rec, &self.rec)
    }
}

struct Merge<F> {
    readers: Vec<BufReader<File>>,
    heap: BinaryHeap<Head<F>>,
    less: F,
}

impl<F: Fn(&Rec, &Rec) -> Ordering + Copy> Merge<F> {
    fn new(runs: Vec<PathBuf>, less: F) -> Result<Self, String> {
        let mut readers = Vec::with_capacity(runs.len());
        let mut heap = BinaryHeap::new();
        for (run, p) in runs.iter().enumerate() {
            let mut r = BufReader::new(File::open(p).map_err(es)?);
            if let Some(rec) = Rec::read(&mut r).map_err(es)? {
                heap.push(Head { rec, run, less });
            }
            readers.push(r);
        }
        Ok(Merge { readers, heap, less })
    }
}

impl<F: Fn(&Rec, &Rec) -> Ordering + Copy> Iterator for Merge<F> {
    type Item = Result<Rec, String>;
    fn next(&mut self) -> Option<Self::Item> {
        let head = self.heap.pop()?;
        match Rec::read(&mut self.readers[head.run]) {
            Ok(Some(rec)) => self.heap.push(Head { rec, run: head.run, less: self.less }),
            Ok(None) => {}
            Err(e) => return Some(Err(es(e))),
        }
        Some(Ok(head.rec))
    }
}
