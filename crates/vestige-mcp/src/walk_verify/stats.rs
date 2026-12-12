//! The statistics of `--flaky`: exact tests, no normal approximations.
//!
//! * [`fisher_p`]: one-sided Fisher exact test, the upper tail of the
//!   hypergeometric distribution. It decides whether the two ends differ at
//!   all and, at the end, whether the first bad commit does.
//! * [`Wald`]: Wald's sequential probability ratio test between the two
//!   failure rates measured on the ends. It decides one commit with as few
//!   runs as the evidence allows.
//! * [`rate_lower`] and [`rate_upper`]: exact (Clopper-Pearson) bounds on a
//!   failure rate, found by bisection on the binomial CDF. They give the
//!   "at least N times more likely" figure.
//!
//! Each function is the reference tool's function of the same name with its
//! arithmetic in the same order: the binomial CDF sums its terms with the
//! compensated summation Python's `sum()` uses, the solve is 60 halvings of
//! `[0, 1]`. Binomial coefficients are exact integers while they fit 128
//! bits (any count of up to 131 runs in all) and floats from there on,
//! where the reference tool keeps exact integers; the difference is below
//! 1e-12 relative for the run counts the command accepts, against decision
//! thresholds of 0.001 and 0.01.

/// `--baseline-max` and `--strength-runs` may not exceed this. Up to here
/// every binomial coefficient the tests need is a finite float.
pub(super) const MAX_FIXED_RUNS: u64 = 500;

/// The two ends differ, or the first bad commit matters, below this p.
pub(super) const BASELINE_P: f64 = 0.001;

/// The REPEATED rung holds below this p.
pub(super) const REPEATED_P: f64 = 0.01;

/// Confidence of each one-sided rate bound: 97.5%, so the pair is a 95%
/// statement.
const CONFIDENCE: f64 = 0.975;

/// Python 3.12's `sum()` of floats: Neumaier's compensated summation.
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
        if self.carry != 0.0 && self.carry.is_finite() {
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

/// The binomial coefficient C(n, k) as a float: exact (the integer, rounded
/// once) while it fits 128 bits, a running product of floats beyond that.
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
                // C(n-k+j, j) = C(n-k+j-1, j-1) * factor / j, an integer.
                // With the common part of factor and j taken out of both,
                // what is left of j divides the running value, so dividing
                // first is exact and overflows only when the result does.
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

/// P(X <= k) for X ~ Binomial(n, p).
pub(super) fn binom_cdf(k: u64, n: u64, p: f64) -> f64 {
    let mut sum = Sum::default();
    // Terms past n are zero.
    for i in 0..=k.min(n) {
        sum.add(choose(n, i) * p.powf(u64_to_f64(i)) * (1.0 - p).powf(u64_to_f64(n - i)));
    }
    sum.value()
}

/// The p in `[0, 1]` where a function that decreases in p crosses `target`.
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

/// Exact (Clopper-Pearson) 97.5% lower bound on a failure rate after `k`
/// failures in `n` runs.
pub(super) fn rate_lower(k: u64, n: u64) -> f64 {
    if k == 0 {
        0.0
    } else {
        solve(|p| binom_cdf(k - 1, n, p), CONFIDENCE)
    }
}

/// Exact (Clopper-Pearson) 97.5% upper bound on a failure rate after `k`
/// failures in `n` runs.
pub(super) fn rate_upper(k: u64, n: u64) -> f64 {
    if k >= n {
        1.0
    } else {
        solve(|p| binom_cdf(k, n, p), 1.0 - CONFIDENCE)
    }
}

/// One-sided Fisher exact test: the chance of `f1` or more of all the
/// failures landing on the first side (`n1` runs) when both sides fail
/// equally often. `f0` failures in `n0` runs is the other side.
///
/// NaN when the counts are too large for a finite binomial coefficient
/// (beyond [`MAX_FIXED_RUNS`] a side); a NaN is below no threshold, so it
/// can only read as "not decided".
pub(super) fn fisher_p(f1: u64, n1: u64, f0: u64, n0: u64) -> f64 {
    // Saturating: the counts may come from a report someone else wrote.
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

/// What `--flaky` measured on the two ends, and how sure a verdict on one
/// commit has to be.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stats {
    /// Failure rate on the good end, smoothed.
    pub p0: f64,
    /// The failure rate a bad commit is judged against: the exact 97.5%
    /// lower bound of the bad end's rate.
    pub p1: f64,
    /// The bad end's rate as measured, smoothed. Not what is tested against.
    pub p1_point_estimate: f64,
    /// Accepted chance of calling a good commit bad.
    pub alpha: f64,
    /// Accepted chance of calling a bad commit good.
    pub beta: f64,
    /// At most this many runs on one commit.
    pub max_runs: u64,
}

impl Stats {
    /// From `(failures, runs)` on each end.
    ///
    /// The good end's rate is smoothed, `(f + 0.5) / (n + 1)`, so it is
    /// never 0 and every run moves the evidence by a finite step.
    ///
    /// The bad end's measured rate is not what commits are judged against.
    /// The measuring stops as soon as the two ends look different, which
    /// favours a lucky, too-high rate on the bad end; a test against that
    /// estimate calls a truly bad commit good about three times more often
    /// than `--alpha` allows (2.6% at alpha 0.01 and a true rate of 30% in
    /// simulation). Judged against the exact 97.5% lower bound of the rate
    /// it is about 0.1%, for roughly twice the runs on a good commit. The
    /// bound is kept at least half as large again as the good end's rate,
    /// so the two hypotheses never coincide.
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

    /// Whether a sequential test between the two rates can decide anything:
    /// both must be rates, the bad one the larger. It fails when the good
    /// end itself fails more than two times in three.
    pub fn separates(&self) -> bool {
        self.p0 > 0.0 && self.p1 > self.p0 && self.p1 < 1.0
    }
}

/// Wald's sequential probability ratio test of "fails at the bad end's
/// rate" against "fails at the good end's rate", one run at a time.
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

    /// Count one run. `Some("bad")` or `Some("good")` once the evidence
    /// crosses a boundary, `None` while it is still open.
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

    /// The log likelihood ratio so far.
    pub fn log_ratio(&self) -> f64 {
        self.log_ratio
    }
}
