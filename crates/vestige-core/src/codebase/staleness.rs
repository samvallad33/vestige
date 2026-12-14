//! Kaplan-Meier product-limit staleness probability estimator over verification observations.

use std::cmp::Ordering;

/// Total observations required before fitting.
pub const MIN_OBSERVATIONS: usize = 12;
/// Observed drift detections required before fitting.
pub const MIN_EVENTS: usize = 4;

/// One verification outcome reduced to age and drift indicator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StalenessObservation {
    pub age_days: f64,
    pub drifted: bool,
}

/// Fitted product-limit estimator over verification history.
#[derive(Debug, Clone)]
pub struct StalenessPredictor {
    steps: Vec<(f64, f64)>,
    events: usize,
    observations: usize,
}

impl StalenessPredictor {
    /// Fit from verification history; returns `None` when evidence is insufficient.
    pub fn fit(observations: &[StalenessObservation]) -> Option<Self> {
        let mut sorted: Vec<StalenessObservation> = observations
            .iter()
            .copied()
            .filter(|obs| obs.age_days.is_finite() && obs.age_days >= 0.0)
            .collect();
        let events = sorted.iter().filter(|obs| obs.drifted).count();
        if sorted.len() < MIN_OBSERVATIONS || events < MIN_EVENTS {
            return None;
        }

        sorted.sort_by(|a, b| a.age_days.total_cmp(&b.age_days));

        let mut steps = Vec::new();
        let mut survival = 1.0_f64;
        let total = sorted.len();
        let mut index = 0;
        while let Some(cur) = sorted.get(index) {
            let age = cur.age_days;
            let mut events_here = 0usize;
            let mut group_end = index;
            while let Some(next_obs) = sorted.get(group_end)
                && next_obs.age_days.total_cmp(&age) == Ordering::Equal
            {
                if next_obs.drifted {
                    events_here += 1;
                }
                group_end += 1;
            }
            if events_here > 0 {
                let events_f = f64::from(u32::try_from(events_here).unwrap_or(u32::MAX));
                let risk_f = f64::from(u32::try_from(total - index).unwrap_or(u32::MAX));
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

    /// Stepwise `P(stale by age_days)` without extrapolating beyond the last observed event age.
    pub fn predict_stale_probability(&self, age_days: f64) -> f64 {
        let mut survival = 1.0;
        for &(age, step_survival) in &self.steps {
            if age_days >= age {
                survival = step_survival;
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
