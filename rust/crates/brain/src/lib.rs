pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn norm(a: &[f32]) -> f32 {
    dot(a, a).sqrt()
}

pub fn cos(a: &[f32], b: &[f32]) -> f32 {
    dot(a, b) / (norm(a) * norm(b)).max(1e-12)
}

pub fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn unit(seed: u64, idx: u64) -> f64 {
    (mix(seed ^ mix(idx)) >> 11) as f64 / (1u64 << 53) as f64
}

pub fn coverage_keep(seed: u64, idx: u64, ratio: f32) -> bool {
    unit(seed, idx) < ratio as f64
}

#[derive(Clone, Copy, Debug)]
pub struct AxisCfg {
    pub alpha: f32,
    pub damping: f32,
    pub clip: f32,
    pub min_cos: f32,
    pub decay: f32,
}

pub const AXIS: AxisCfg = AxisCfg { alpha: 0.05, damping: 0.9, clip: 1.0, min_cos: 0.0, decay: 0.5 };

pub struct MovingAxis {
    pub u: Vec<f32>,
    pub u_best: Vec<f32>,
    pub alpha: f32,
    cfg: AxisCfg,
    scratch: Vec<f32>,
}

impl MovingAxis {
    pub fn new(dim: usize, cfg: AxisCfg) -> Self {
        let mut u = vec![0.0; dim];
        if let Some(x) = u.first_mut() {
            *x = 1.0;
        }
        Self { u_best: u.clone(), scratch: vec![0.0; dim], u, alpha: cfg.alpha, cfg }
    }

    pub fn step(&mut self, delta: &[f32]) -> Option<f32> {
        let dn = norm(delta);
        if !dn.is_finite() || dn == 0.0 {
            return None;
        }
        let s = self.alpha * self.cfg.damping * (self.cfg.clip / dn).min(1.0);
        for ((o, u), d) in self.scratch.iter_mut().zip(&self.u).zip(delta) {
            *o = u + s * d;
        }
        let n = norm(&self.scratch).max(1e-12);
        for o in self.scratch.iter_mut() {
            *o /= n;
        }
        if dot(&self.scratch, &self.u_best) < self.cfg.min_cos {
            self.alpha *= self.cfg.decay;
            return None;
        }
        let drift = 1.0 - dot(&self.scratch, &self.u);
        std::mem::swap(&mut self.u, &mut self.scratch);
        Some(drift)
    }

    pub fn commit_best(&mut self) {
        self.u_best.copy_from_slice(&self.u);
    }

    pub fn rollback(&mut self) {
        self.u.copy_from_slice(&self.u_best);
        self.alpha *= self.cfg.decay;
    }
}

pub struct Gate {
    mu: f32,
    var: f32,
    beta: f32,
    band: f32,
    seen: u32,
    warm: u32,
}

impl Gate {
    pub fn new(beta: f32, band: f32, warm: u32) -> Self {
        Self { mu: 0.0, var: 1.0, beta, band, seen: 0, warm }
    }

    pub fn accept(&mut self, s: f32) -> bool {
        let sigma = self.var.sqrt().max(1e-6);
        let ok = self.seen < self.warm || s >= self.mu - self.band * sigma;
        let d = s - self.mu;
        self.mu += (1.0 - self.beta) * d;
        self.var = self.beta * self.var + (1.0 - self.beta) * d * d;
        self.seen = self.seen.saturating_add(1);
        ok
    }
}

/// Bloom filter with two independent bit positions per key (k = 2).
///
/// A single-hash filter saturates quickly: its false-positive rate is roughly
/// `n / m` once `n` keys are inserted, so large streams silently lose unique rows.
/// With k = 2 the estimated rate is `fill_ratio()^2`, and `with_capacity` sizes the
/// bit array from the expected number of keys so the target stays low.
pub struct Bloom {
    bits: Vec<u64>,
    mask: u64,
    log2_bits: u32,
}

impl Bloom {
    /// Largest supported table: 2^30 bits = 128 MiB.
    pub const MAX_LOG2_BITS: u32 = 30;
    /// Smallest supported table: 2^16 bits = 8 KiB.
    pub const MIN_LOG2_BITS: u32 = 16;

    pub fn new(log2_bits: u32) -> Self {
        let log2_bits = log2_bits.clamp(Self::MIN_LOG2_BITS, Self::MAX_LOG2_BITS);
        Self {
            bits: vec![0u64; 1usize << (log2_bits - 6)],
            mask: (1u64 << log2_bits) - 1,
            log2_bits,
        }
    }

    /// Sizes the table for `expected` keys at about 16 bits per key.
    pub fn with_capacity(expected: usize) -> Self {
        let target = (expected.max(1) as u64).saturating_mul(16);
        let log2 = 64 - (target - 1).leading_zeros();
        Self::new(log2)
    }

    pub fn log2_bits(&self) -> u32 {
        self.log2_bits
    }

    pub fn clear(&mut self) {
        self.bits.iter_mut().for_each(|w| *w = 0);
    }

    #[inline]
    fn positions(&self, h: u64) -> (usize, u64, usize, u64) {
        let i1 = h & self.mask;
        let i2 = mix(h ^ 0xA5A5_A5A5_5A5A_5A5A) & self.mask;
        ((i1 >> 6) as usize, 1u64 << (i1 & 63), (i2 >> 6) as usize, 1u64 << (i2 & 63))
    }

    /// Inserts `h` and returns `true` when it was (probably) already present.
    pub fn insert(&mut self, h: u64) -> bool {
        let (w1, b1, w2, b2) = self.positions(h);
        let seen = (self.bits[w1] & b1 != 0) && (self.bits[w2] & b2 != 0);
        self.bits[w1] |= b1;
        self.bits[w2] |= b2;
        seen
    }

    /// Fraction of bits set, in `[0, 1]`. Above roughly 0.5 the filter is saturated.
    pub fn fill_ratio(&self) -> f64 {
        let set: u64 = self.bits.iter().map(|w| w.count_ones() as u64).sum();
        set as f64 / (1u64 << self.log2_bits) as f64
    }

    /// Estimated false-positive rate for a fresh membership query (k = 2).
    pub fn estimated_fpr(&self) -> f64 {
        let f = self.fill_ratio();
        f * f
    }
}

pub fn simhash(items: impl Iterator<Item = u64>) -> u64 {
    let mut v = [0i32; 64];
    for it in items {
        let h = mix(it);
        for (b, c) in v.iter_mut().enumerate() {
            *c += if (h >> b) & 1 == 1 { 1 } else { -1 };
        }
    }
    v.iter().enumerate().fold(0u64, |acc, (b, &c)| if c > 0 { acc | (1u64 << b) } else { acc })
}

pub fn clean(x: &[f32], y: f32, score: f32) -> bool {
    y.is_finite()
        && score.is_finite()
        && y.abs() <= 1e4
        && x.iter().all(|v| v.is_finite() && v.abs() <= 1e4)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Noise,
    Duplicate,
    Accepted,
    Coverage,
    Rejected,
}

pub struct Pipeline {
    bloom: Bloom,
    gate: Gate,
    seed: u64,
    coverage: f32,
}

impl Pipeline {
    pub fn new(seed: u64, coverage: f32) -> Self {
        Self { bloom: Bloom::with_capacity(1 << 20), gate: Gate::new(0.99, 1.0, 64), seed, coverage }
    }

    pub fn new_epoch(&mut self) {
        self.bloom.clear();
    }

    pub fn judge(&mut self, idx: u64, x: &[f32], y: f32, score: f32) -> Verdict {
        if !clean(x, y, score) {
            return Verdict::Noise;
        }
        let h = simhash(
            x.iter()
                .enumerate()
                .map(|(j, v)| ((j as u64) << 32) ^ ((v * 64.0).round() as i64 as u64)),
        );
        if self.bloom.insert(h) {
            return Verdict::Duplicate;
        }
        if self.gate.accept(score) {
            return Verdict::Accepted;
        }
        if coverage_keep(self.seed, idx, self.coverage) {
            Verdict::Coverage
        } else {
            Verdict::Rejected
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Improved,
    Stable,
    Rollback,
}

pub struct Guard {
    best: f32,
    drift_ema: f32,
    strikes: u32,
    n: u32,
}

impl Guard {
    pub fn new() -> Self {
        Self { best: f32::INFINITY, drift_ema: 0.0, strikes: 0, n: 0 }
    }

    pub fn best(&self) -> f32 {
        self.best
    }

    pub fn observe(&mut self, val: f32, drift: f32) -> Action {
        let spike = self.n >= 5 && drift > 3.0 * self.drift_ema.max(1e-6);
        let regress = val > self.best * 1.001 + 1e-6;
        let bad = spike || regress || !val.is_finite();
        self.drift_ema = if self.n == 0 { drift } else { 0.9 * self.drift_ema + 0.1 * drift };
        self.n += 1;
        if bad {
            self.strikes += 1;
            if self.strikes >= 2 {
                self.strikes = 0;
                return Action::Rollback;
            }
            return Action::Stable;
        }
        self.strikes = 0;
        if val < self.best {
            self.best = val;
            Action::Improved
        } else {
            Action::Stable
        }
    }
}

impl Default for Guard {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_reports_second_occurrence_as_seen() {
        let mut b = Bloom::with_capacity(1000);
        assert!(!b.insert(42), "first insert must not report seen");
        assert!(b.insert(42), "second insert must report seen");
    }

    #[test]
    fn capacity_sizing_is_power_of_two_at_16_bits_per_key() {
        // 100_000 keys * 16 = 1_600_000 -> smallest power of two >= that is 2^21.
        assert_eq!(Bloom::with_capacity(100_000).log2_bits(), 21);
        // 1000 keys would need 2^14, but the table is clamped up to the minimum.
        assert_eq!(Bloom::with_capacity(1000).log2_bits(), Bloom::MIN_LOG2_BITS);
        // Clamped at both ends.
        assert_eq!(Bloom::with_capacity(0).log2_bits(), Bloom::MIN_LOG2_BITS);
        assert_eq!(Bloom::with_capacity(usize::MAX / 2).log2_bits(), Bloom::MAX_LOG2_BITS);
    }

    #[test]
    fn clear_resets_fill() {
        let mut b = Bloom::with_capacity(10_000);
        for i in 0..10_000u64 {
            b.insert(mix(i));
        }
        assert!(b.fill_ratio() > 0.0);
        b.clear();
        assert_eq!(b.fill_ratio(), 0.0);
    }

    /// Measured false-positive rate at 1/16 load must be far below the
    /// single-hash rate (about 1/16 = 6.25%) that the old filter produced.
    #[test]
    fn two_hash_false_positive_rate_is_low_at_design_load() {
        let n: u64 = 1 << 20;
        let mut b = Bloom::with_capacity(n as usize); // 2^24 bits, n/m = 1/16
        for i in 0..n {
            b.insert(mix(i));
        }
        let probes: u64 = 1 << 18;
        let mut fp = 0u64;
        for i in 0..probes {
            if b.insert(mix(i + (1u64 << 40))) {
                fp += 1;
            }
        }
        let measured = fp as f64 / probes as f64;
        let estimated = b.estimated_fpr();
        assert!(measured < 0.03, "measured FPR {measured} too high");
        assert!(
            (measured - estimated).abs() < 0.01,
            "estimate {estimated} should track measurement {measured}"
        );
    }
}
