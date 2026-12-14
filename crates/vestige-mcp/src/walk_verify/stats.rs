//! Exact binomial, Fisher exact, Clopper-Pearson, and Wald SPRT statistics for `--flaky`.

pub(super) const MAX_FIXED_RUNS: u64 = 500;
pub(super) const BASELINE_P: f64 = 0.001;
pub(super) const REPEATED_P: f64 = 0.01;
const CONFIDENCE: f64 = 0.975;

/// Python 3.12 Neumaier compensated summation.
#[derive(Default)]
struct Sum {
    total: f64,
    carry: f64,
}

impl Sum {
    fn add(&mut self, x: f64) {
        let next = self.total + x;
        self.carry += if self.total.abs() >= x.abs() {
            (self.total - next) + x
        } else {
            (x - next) + self.total
        };
        self.total = next;
    }

    fn value(&self) -> f64 {
        if (self.carry.to_bits() & !(1u64 << 63)) != 0 && self.carry.is_finite() {
            self.total + self.carry
        } else {
            self.total
        }
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "binomial coefficients up to 2^128 exceed 53-bit f64 mantissa and require single-rounding IEEE-754 integer-to-float conversion"
)]
fn u128_to_f64(value: u128) -> f64 {
    value as f64
}

#[allow(
    clippy::cast_precision_loss,
    reason = "unbounded u64 run counts and binomial factors require IEEE-754 float conversion for probability math"
)]
fn u64_to_f64(value: u64) -> f64 {
    value as f64
}

pub(super) fn choose(n: u64, k: u64) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    let mut exact: u128 = 1;
    let mut float: Option<f64> = None;
    for j in 1..=k {
        let factor = n - k + j;
        float = match float {
            None => {
                let common = gcd(factor, j);
                let reduced = exact / u128::from(j / common);
                match reduced.checked_mul(u128::from(factor / common)) {
                    Some(next) => {
                        exact = next;
                        None
                    }
                    None => Some(u128_to_f64(exact) * u64_to_f64(factor) / u64_to_f64(j)),
                }
            }
            Some(value) => Some(value * u64_to_f64(factor) / u64_to_f64(j)),
        };
    }
    float.unwrap_or_else(|| u128_to_f64(exact))
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

pub(super) fn binom_cdf(k: u64, n: u64, p: f64) -> f64 {
    let mut sum = Sum::default();
    for i in 0..=k.min(n) {
        sum.add(choose(n, i) * p.powf(u64_to_f64(i)) * (1.0 - p).powf(u64_to_f64(n - i)));
    }
    sum.value()
}

fn solve(f: impl Fn(f64) -> f64, target: f64) -> f64 {
    let (mut low, mut high) = (0.0f64, 1.0f64);
    for _ in 0..60 {
        let middle = f64::midpoint(low, high);
        if f(middle) > target {
            low = middle;
        } else {
            high = middle;
        }
    }
    f64::midpoint(low, high)
}

pub(super) fn rate_lower(k: u64, n: u64) -> f64 {
    if k == 0 {
        0.0
    } else {
        solve(|p| binom_cdf(k - 1, n, p), CONFIDENCE)
    }
}

pub(super) fn rate_upper(k: u64, n: u64) -> f64 {
    if k >= n {
        1.0
    } else {
        solve(|p| binom_cdf(k, n, p), 1.0 - CONFIDENCE)
    }
}

pub(super) fn fisher_p(f1: u64, n1: u64, f0: u64, n0: u64) -> f64 {
    let (total, fails) = (n1.saturating_add(n0), f1.saturating_add(f0));
    let all = choose(total, n1);
    if !all.is_finite() {
        return f64::NAN;
    }
    let mut tail = Sum::default();
    for x in f1..=fails.min(n1) {
        tail.add(choose(fails, x) * choose(total - fails.min(total), n1 - x));
    }
    (tail.value() / all).min(1.0)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stats {
    pub p0: f64,
    pub p1: f64,
    pub p1_point_estimate: f64,
    pub alpha: f64,
    pub beta: f64,
    pub max_runs: u64,
}

impl Stats {
    pub fn measured(good: (u64, u64), bad: (u64, u64), alpha: f64, max_runs: u64) -> Self {
        let smoothed =
            |(fails, runs): (u64, u64)| (u64_to_f64(fails) + 0.5) / (u64_to_f64(runs) + 1.0);
        let p0 = smoothed(good);
        Self {
            p0,
            p1: rate_lower(bad.0, bad.1).max(p0 * 1.5),
            p1_point_estimate: smoothed(bad),
            alpha,
            beta: alpha,
            max_runs,
        }
    }

    pub fn separates(&self) -> bool {
        self.p0 > 0.0 && self.p1 > self.p0 && self.p1 < 1.0
    }
}

#[derive(Debug, Clone)]
pub struct Wald {
    up: f64,
    down: f64,
    on_fail: f64,
    on_pass: f64,
    log_ratio: f64,
}

impl Wald {
    pub fn new(stats: &Stats) -> Self {
        Self {
            up: ((1.0 - stats.beta) / stats.alpha).ln(),
            down: (stats.beta / (1.0 - stats.alpha)).ln(),
            on_fail: (stats.p1 / stats.p0).ln(),
            on_pass: ((1.0 - stats.p1) / (1.0 - stats.p0)).ln(),
            log_ratio: 0.0,
        }
    }

    pub fn observe(&mut self, failed: bool) -> Option<&'static str> {
        self.log_ratio += if failed { self.on_fail } else { self.on_pass };
        if self.log_ratio >= self.up {
            Some("bad")
        } else if self.log_ratio <= self.down {
            Some("good")
        } else {
            None
        }
    }

    pub fn log_ratio(&self) -> f64 {
        self.log_ratio
    }
}
