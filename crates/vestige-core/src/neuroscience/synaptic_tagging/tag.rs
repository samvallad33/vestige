use super::{
    DEFAULT_BACKWARD_HOURS, DEFAULT_FORWARD_HOURS, DateTime, Deserialize, Duration, Serialize, Utc,
};

/// Decay function for synaptic tag strength.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum DecayFunction {
    #[default]
    Exponential,
    Linear,
    Power,
    Logarithmic,
}

impl DecayFunction {
    pub fn apply(&self, initial_strength: f64, hours_elapsed: f64, lifetime_hours: f64) -> f64 {
        if hours_elapsed <= 0.0 {
            return initial_strength;
        }
        if hours_elapsed >= lifetime_hours {
            return 0.0;
        }
        let (t, l) = (hours_elapsed, lifetime_hours);
        let decayed = match self {
            Self::Exponential => initial_strength * (-(4.605 / l) * t).exp(),
            Self::Linear => initial_strength * (1.0 - t / l),
            Self::Power => initial_strength * (1.0 + t / l).powf(-0.5),
            Self::Logarithmic => initial_strength * (1.0 - (1.0 + t).ln() / (1.0 + l).ln()),
        };
        decayed.clamp(0.0, 1.0)
    }
}

/// Temporary molecular marker flagging a memory as eligible for retroactive capture.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SynapticTag {
    pub memory_id: String,
    pub created_at: DateTime<Utc>,
    pub tag_strength: f64,
    pub initial_strength: f64,
    pub captured: bool,
    pub capture_event: Option<String>,
    pub captured_at: Option<DateTime<Utc>>,
    pub encoding_context: Option<String>,
}

impl SynapticTag {
    pub fn new(memory_id: &str) -> Self {
        Self::build(memory_id, 1.0, None)
    }

    pub fn with_strength(memory_id: &str, strength: f64) -> Self {
        Self::build(memory_id, strength.clamp(0.0, 1.0), None)
    }

    pub fn with_context(memory_id: &str, context: &str) -> Self {
        Self::build(memory_id, 1.0, Some(context.to_string()))
    }

    pub(super) fn build(memory_id: &str, strength: f64, encoding_context: Option<String>) -> Self {
        Self {
            memory_id: memory_id.to_string(),
            created_at: Utc::now(),
            tag_strength: strength,
            initial_strength: strength,
            captured: false,
            capture_event: None,
            captured_at: None,
            encoding_context,
        }
    }

    pub fn current_strength(&self, decay_fn: DecayFunction, lifetime_hours: f64) -> f64 {
        decay_fn.apply(self.initial_strength, self.age_hours(), lifetime_hours)
    }

    pub fn is_active(
        &self,
        decay_fn: DecayFunction,
        lifetime_hours: f64,
        min_strength: f64,
    ) -> bool {
        !self.captured && self.current_strength(decay_fn, lifetime_hours) >= min_strength
    }

    pub fn capture(&mut self, event_id: &str) {
        self.captured = true;
        self.capture_event = Some(event_id.to_string());
        self.captured_at = Some(Utc::now());
    }

    pub fn age_hours(&self) -> f64 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "elapsed milliseconds converted to f64 hours"
        )]
        let ms = (Utc::now() - self.created_at).num_milliseconds() as f64;
        ms / 3_600_000.0
    }
}

/// Asymmetric backward/forward temporal window for PRP capture.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CaptureWindow {
    pub backward_hours: f64,
    pub forward_hours: f64,
    pub decay_function: DecayFunction,
}

impl Default for CaptureWindow {
    fn default() -> Self {
        Self::new(DEFAULT_BACKWARD_HOURS, DEFAULT_FORWARD_HOURS)
    }
}

impl CaptureWindow {
    pub const fn new(backward_hours: f64, forward_hours: f64) -> Self {
        Self {
            backward_hours,
            forward_hours,
            decay_function: DecayFunction::Exponential,
        }
    }

    pub const fn with_decay(
        backward_hours: f64,
        forward_hours: f64,
        decay_fn: DecayFunction,
    ) -> Self {
        Self {
            backward_hours,
            forward_hours,
            decay_function: decay_fn,
        }
    }

    pub fn capture_probability(
        &self,
        memory_time: DateTime<Utc>,
        event_time: DateTime<Utc>,
    ) -> Option<f64> {
        #[allow(
            clippy::cast_precision_loss,
            reason = "elapsed minutes converted to f64 hours for capture decay"
        )]
        let diff_hours = (event_time - memory_time).num_minutes() as f64 / 60.0;
        let (dist, bound) = if diff_hours > 0.0 {
            (diff_hours, self.backward_hours)
        } else {
            (diff_hours.abs(), self.forward_hours)
        };
        (dist <= bound).then(|| self.decay_function.apply(1.0, dist, bound))
    }

    pub(super) fn shift_bounded(
        event_time: DateTime<Utc>,
        hours: f64,
        forward: bool,
        fallback: DateTime<Utc>,
    ) -> DateTime<Utc> {
        let mins = hours * 60.0;
        if !mins.is_finite() || mins.abs() > 1e13 {
            return fallback;
        }
        #[allow(
            clippy::cast_possible_truncation,
            reason = "finite minutes bounded by 1e13 fits safely inside i64"
        )]
        let mins_i64 = mins as i64;
        Duration::try_minutes(mins_i64)
            .and_then(|d| {
                if forward {
                    event_time.checked_add_signed(d)
                } else {
                    event_time.checked_sub_signed(d)
                }
            })
            .unwrap_or(fallback)
    }

    pub fn window_start(&self, event_time: DateTime<Utc>) -> DateTime<Utc> {
        Self::shift_bounded(
            event_time,
            self.backward_hours,
            false,
            DateTime::<Utc>::MIN_UTC,
        )
    }

    pub fn window_end(&self, event_time: DateTime<Utc>) -> DateTime<Utc> {
        Self::shift_bounded(
            event_time,
            self.forward_hours,
            true,
            DateTime::<Utc>::MAX_UTC,
        )
    }

    pub fn is_in_window(&self, memory_time: DateTime<Utc>, event_time: DateTime<Utc>) -> bool {
        memory_time >= self.window_start(event_time) && memory_time <= self.window_end(event_time)
    }
}
