//! Paired uncertainty for per-case outcomes.
//!
//! Two systems scored on the same cases are not independent samples, so their
//! accuracies are compared on the *discordant* cases: the ones only one of them
//! got right. This module gives the exact McNemar test on those counts and a
//! seeded paired bootstrap interval for the accuracy difference. Both are
//! deterministic, so a reported interval reproduces byte for byte.
//!
//! With seven or twelve probes the interval is wide. That is the point of
//! printing it: a 7/7 against 5/7 is two discordant cases, and the exact test
//! says so.

/// The outcome of comparing system `a` with system `b` case by case.
#[derive(Debug, Clone, PartialEq)]
pub struct PairedComparison {
    pub n: usize,
    /// Both correct.
    pub both: usize,
    /// Only `a` correct.
    pub only_a: usize,
    /// Only `b` correct.
    pub only_b: usize,
    /// Neither correct.
    pub neither: usize,
    /// Accuracy of `a` minus accuracy of `b`.
    pub diff: f64,
    /// 95% paired bootstrap percentile interval for `diff`.
    pub ci_low: f64,
    pub ci_high: f64,
    /// Exact two-sided McNemar p-value on the discordant cases.
    pub p_value: f64,
    pub resamples: usize,
    pub seed: u64,
}

impl std::fmt::Display for PairedComparison {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "n={} both={} only_a={} only_b={} neither={} diff={:+.3} 95% CI [{:+.3}, {:+.3}] McNemar exact p={:.3}",
            self.n,
            self.both,
            self.only_a,
            self.only_b,
            self.neither,
            self.diff,
            self.ci_low,
            self.ci_high,
            self.p_value
        )
    }
}

/// Default resample count. Large enough that the percentile interval is
/// stable to the printed precision, small enough to stay instantaneous.
pub const RESAMPLES: usize = 10_000;
/// Fixed seed so a printed interval is reproducible.
pub const SEED: u64 = 0x5EED_DCB1_1A2B_3C4D;

/// Compare two equal-length per-case outcome vectors.
///
/// Panics never: vectors of different length are compared on their common
/// prefix, and an empty comparison reports zeros with p = 1.
pub fn compare(a: &[bool], b: &[bool], resamples: usize, seed: u64) -> PairedComparison {
    let n = a.len().min(b.len());
    let (mut both, mut only_a, mut only_b, mut neither) = (0, 0, 0, 0);
    for i in 0..n {
        match (a[i], b[i]) {
            (true, true) => both += 1,
            (true, false) => only_a += 1,
            (false, true) => only_b += 1,
            (false, false) => neither += 1,
        }
    }
    let diff = if n == 0 {
        0.0
    } else {
        (only_a as f64 - only_b as f64) / n as f64
    };
    let (ci_low, ci_high) = bootstrap_diff_ci(&a[..n], &b[..n], resamples, seed);
    PairedComparison {
        n,
        both,
        only_a,
        only_b,
        neither,
        diff,
        ci_low,
        ci_high,
        p_value: mcnemar_exact(only_a, only_b),
        resamples,
        seed,
    }
}

/// Exact two-sided McNemar test: under the null each discordant case is a fair
/// coin, so the smaller discordant count is Binomial(b + c, 1/2).
pub fn mcnemar_exact(b: usize, c: usize) -> f64 {
    let n = b + c;
    if n == 0 {
        return 1.0;
    }
    let k = b.min(c);
    // Sum C(n, i) / 2^n for i <= k, iterating the ratio so nothing overflows.
    let mut term = 0.5f64.powi(n as i32);
    let mut tail = term;
    for i in 0..k {
        term *= (n - i) as f64 / (i + 1) as f64;
        tail += term;
    }
    (2.0 * tail).min(1.0)
}

/// Paired bootstrap: resample *cases* (keeping each case's pair together) and
/// take the 2.5th and 97.5th percentiles of the accuracy difference.
pub fn bootstrap_diff_ci(a: &[bool], b: &[bool], resamples: usize, seed: u64) -> (f64, f64) {
    let n = a.len().min(b.len());
    if n == 0 || resamples == 0 {
        return (0.0, 0.0);
    }
    let per_case: Vec<f64> = (0..n)
        .map(|i| f64::from(u8::from(a[i])) - f64::from(u8::from(b[i])))
        .collect();
    let mut rng = XorShift64::new(seed);
    let mut diffs: Vec<f64> = Vec::with_capacity(resamples);
    for _ in 0..resamples {
        let mut sum = 0.0;
        for _ in 0..n {
            sum += per_case[rng.below(n)];
        }
        diffs.push(sum / n as f64);
    }
    diffs.sort_by(f64::total_cmp);
    let last = (resamples - 1) as f64;
    let lo = diffs[(0.025 * last).floor() as usize];
    let hi = diffs[(0.975 * last).ceil() as usize];
    (lo, hi)
}

/// xorshift64* — a small deterministic generator. Not for anything secret.
#[derive(Debug, Clone)]
pub struct XorShift64(u64);

impl XorShift64 {
    pub fn new(seed: u64) -> Self {
        XorShift64(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `0..n` (n > 0), by rejection so there is no modulo bias.
    pub fn below(&mut self, n: usize) -> usize {
        let n = n as u64;
        let zone = u64::MAX - (u64::MAX % n);
        loop {
            let x = self.next_u64();
            if x < zone {
                return (x % n) as usize;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcnemar_matches_hand_computed_values() {
        // Two discordant cases, both favouring one side: p = 2 * (1/4) = 0.5.
        assert!((mcnemar_exact(2, 0) - 0.5).abs() < 1e-12);
        // No discordant cases: no evidence of a difference.
        assert_eq!(mcnemar_exact(0, 0), 1.0);
        // 10 vs 0: 2 / 1024.
        assert!((mcnemar_exact(10, 0) - 2.0 / 1024.0).abs() < 1e-12);
        // Symmetric.
        assert_eq!(mcnemar_exact(3, 7), mcnemar_exact(7, 3));
    }

    #[test]
    fn bootstrap_is_seeded_and_brackets_the_difference() {
        let a = [true, true, true, true, true, true, true];
        let b = [true, true, false, false, true, true, true];
        let first = compare(&a, &b, 2000, SEED);
        let second = compare(&a, &b, 2000, SEED);
        assert_eq!(first, second, "same seed, same interval");
        assert!(first.ci_low <= first.diff && first.diff <= first.ci_high);
        assert_eq!((first.only_a, first.only_b), (2, 0));
    }
}
