//! Staleness prediction: infer when a code memory has probably gone stale
//! instead of waiting to be told.
//!
//! The estimator is backcalculation in the Brookmeyer & Gail (1986) sense:
//! staleness is only ever OBSERVED at verification time, some unknown lag
//! after the code actually moved. Each verification is therefore one
//! observation about the capture-to-rot lag distribution:
//!
//! * a verification that found drift at age `a` says rot happened at or
//!   before `a` (an event, interval-censored at the verification age);
//! * a verification that found the code intact at age `a` says rot had not
//!   happened by `a` (a right-censored observation).
//!
//! From those two kinds of evidence a Kaplan-Meier product-limit estimator
//! recovers the survival curve S(t) = P(still fresh at age t), and
//! P(stale by age t) = 1 - S(t) becomes the prediction for a memory of age
//! `t` that has no fresh verification of its own.
//!
//! Honesty rules, in order of importance:
//!
//! 1. **No prediction without evidence.** Below [`MIN_OBSERVATIONS`] total
//!    observations and [`MIN_EVENTS`] actual drift detections, `fit` returns
//!    `None` and callers must say "insufficient verification history", never
//!    a number. A brand-new V31 table predicts nothing.
//! 2. **Unverifiable is not evidence.** An anchor whose file cannot be read
//!    contributes nothing in either direction.
//! 3. **A prediction is a probability, not an accusation.** Callers surface
//!    it as `predictedStaleProbability` next to the memory; nothing is
//!    demoted, suppressed, or deleted on the strength of a prediction.

/// Total (event + censored) observations required before fitting.
pub const MIN_OBSERVATIONS: usize = 12;

/// Observed drift detections required before fitting. A history of only
/// "still fresh" checks cannot locate the onset distribution at all — the
/// mirror image of the success-only lesson from the decay optimizer.
pub const MIN_EVENTS: usize = 4;

/// One verification outcome, reduced to what the estimator needs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StalenessObservation {
    /// Age of the memory at verification time, in days.
    pub age_days: f64,
    /// True if the verification found drift (an event); false if the code
    /// was intact (right-censored).
    pub drifted: bool,
}

/// Fitted product-limit estimator over verification history.
#[derive(Debug, Clone)]
pub struct StalenessPredictor {
    /// (age_days, survival) steps, age ascending, survival non-increasing.
    steps: Vec<(f64, f64)>,
    events: usize,
    observations: usize,
}

impl StalenessPredictor {
    /// Fit from verification history. Returns `None` when the evidence is
    /// insufficient to say anything honest.
    pub fn fit(observations: &[StalenessObservation]) -> Option<Self> {
        let usable: Vec<StalenessObservation> = observations
            .iter()
            .copied()
            .filter(|obs| obs.age_days.is_finite() && obs.age_days >= 0.0)
            .collect();
        let events = usable.iter().filter(|obs| obs.drifted).count();
        if usable.len() < MIN_OBSERVATIONS || events < MIN_EVENTS {
            return None;
        }

        let mut sorted = usable;
        sorted.sort_by(|a, b| a.age_days.total_cmp(&b.age_days));

        // Kaplan-Meier product-limit: at each distinct event age t with d
        // events and n at risk (age >= t), survival *= (1 - d/n).
        let mut steps = Vec::new();
        let mut survival = 1.0_f64;
        let total = sorted.len();
        let mut index = 0;
        while let Some(cur) = sorted.get(index) {
            let age = cur.age_days;
            let mut events_here = 0usize;
            let mut group_end = index;
            while let Some(next_obs) = sorted.get(group_end)
                && next_obs.age_days.total_cmp(&age) == std::cmp::Ordering::Equal
            {
                if next_obs.drifted {
                    events_here += 1;
                }
                group_end += 1;
            }
            if events_here > 0 {
                let at_risk = total - index;
                let events_f = f64::from(u32::try_from(events_here).unwrap_or(u32::MAX));
                let risk_f = f64::from(u32::try_from(at_risk).unwrap_or(u32::MAX));
                survival *= 1.0 - (events_f / risk_f);
                steps.push((age, survival.max(0.0)));
            }
            index = group_end;
        }

        Some(Self {
            steps,
            events,
            observations: total,
        })
    }

    /// P(stale by `age_days`), stepwise from the fitted survival curve.
    ///
    /// Beyond the last observed event age the curve is flat: the estimator
    /// refuses to extrapolate a trend it never saw, so a very old memory
    /// gets the last observed probability, not an invented certainty.
    pub fn predict_stale_probability(&self, age_days: f64) -> f64 {
        let mut survival = 1.0;
        for (age, step_survival) in &self.steps {
            if age_days >= *age {
                survival = *step_survival;
            } else {
                break;
            }
        }
        (1.0 - survival).clamp(0.0, 1.0)
    }

    pub fn events(&self) -> usize {
        self.events
    }

    pub fn observations(&self) -> usize {
        self.observations
    }
}
