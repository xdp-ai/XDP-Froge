//! Complex-number & spectral math primitives for low-hardware, high-accuracy ML:
//! - Euler complex rotation (`z * e^{i theta}`)
//! - Gauss 3-multiply complex linear product (25% fewer multiplies than 4-multiply naive form)
//! - Iterative Cooley-Tukey Radix-2 FFT / IFFT (`O(N log N)` spectral mixing)

use crate::{Result, RtError};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex {
    pub re: f32,
    pub im: f32,
}

impl Complex {
    #[inline]
    pub const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn add(self, other: Self) -> Self {
        Self::new(self.re + other.re, self.im + other.im)
    }

    #[inline]
    pub fn sub(self, other: Self) -> Self {
        Self::new(self.re - other.re, self.im - other.im)
    }

    /// Standard 4-multiply complex product (FMA-friendly, higher numerical precision).
    #[inline]
    pub fn mul(self, other: Self) -> Self {
        Self::new(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )
    }

    /// Gauss 3-multiply trick: computes `(a + ib) * (u + iv)` using 3 real multiplies instead of 4.
    /// Useful for benchmarking; adds extra additions so prefer `mul` when numerical accuracy matters most.
    #[inline]
    pub fn mul_gauss(self, other: Self) -> Self {
        let k1 = self.re * (other.re + other.im);
        let k2 = other.im * (self.re + self.im);
        let k3 = other.re * (self.im - self.re);
        Self::new(k1 - k2, k1 + k3)
    }

    /// Euler rotation by precomputed `(cos, sin)`.
    #[inline]
    pub fn rotate(self, cos: f32, sin: f32) -> Self {
        Self::new(self.re * cos - self.im * sin, self.re * sin + self.im * cos)
    }
}

/// In-place iterative Cooley-Tukey Radix-2 FFT (`O(N log N)`).
/// `buf.len()` must be a power of two.
pub fn fft_radix2(buf: &mut [Complex], inverse: bool) -> Result<()> {
    let n = buf.len();
    if n == 0 || !n.is_power_of_two() {
        return Err(RtError::InvalidArg(format!(
            "FFT length must be a non-zero power of two, got {n}"
        )));
    }

    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let sign = if inverse { 2.0f64 } else { -2.0f64 };
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let step = sign * std::f64::consts::PI / (len as f64);
        for k in 0..half {
            let (s, c) = (step * (k as f64)).sin_cos();
            let w = Complex::new(c as f32, s as f32);
            for start in (0..n).step_by(len) {
                let u = buf[start + k];
                let v = buf[start + k + half].mul(w);
                buf[start + k] = u.add(v);
                buf[start + k + half] = u.sub(v);
            }
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f32);
        for c in buf.iter_mut() {
            c.re *= inv_n;
            c.im *= inv_n;
        }
    }
    Ok(())
}

/// Fast `O(N log N)` linear (causal) convolution via FFT.
/// Zero-pads to `(x.len() + kernel.len() - 1).next_power_of_two()` to avoid wrap-around aliasing.
pub fn spectral_convolve(x: &[f32], kernel: &[f32]) -> Result<Vec<f32>> {
    if x.is_empty() || kernel.is_empty() {
        return Ok(vec![0.0; x.len()]);
    }
    let n = (x.len() + kernel.len() - 1).next_power_of_two();
    let mut fx = vec![Complex::default(); n];
    let mut fk = vec![Complex::default(); n];
    for (i, &v) in x.iter().enumerate() {
        fx[i].re = v;
    }
    for (i, &v) in kernel.iter().enumerate() {
        fk[i].re = v;
    }
    fft_radix2(&mut fx, false)?;
    fft_radix2(&mut fk, false)?;
    for i in 0..n {
        fx[i] = fx[i].mul(fk[i]);
    }
    fft_radix2(&mut fx, true)?;
    Ok(fx.into_iter().take(x.len()).map(|c| c.re).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direct_causal_convolve(x: &[f32], k: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; x.len()];
        for i in 0..x.len() {
            for j in 0..k.len() {
                if i >= j {
                    out[i] += x[i - j] * k[j];
                }
            }
        }
        out
    }

    #[test]
    fn spectral_matches_direct_linear() {
        for &len in &[3usize, 4, 5, 100] {
            let x: Vec<f32> = (0..len).map(|i| (i as f32 + 1.0) * 0.25).collect();
            let k = vec![1.0f32, -0.5, 0.25];
            let got = spectral_convolve(&x, &k).unwrap();
            let exp = direct_causal_convolve(&x, &k);
            for (a, b) in got.iter().zip(exp.iter()) {
                assert!((a - b).abs() < 1e-3, "len={len}: got {a}, expected {b}");
            }
        }
    }
}
