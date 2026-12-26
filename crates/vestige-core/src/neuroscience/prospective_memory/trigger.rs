use super::{Context, DateTime, Datelike, Deserialize, Duration, Serialize, Utc};

/// Priority levels for intentions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, Default)]
pub enum Priority {
    Low = 1,
    #[default]
    Normal = 2,
    High = 3,
    Critical = 4,
}

impl Priority {
    pub const fn value(&self) -> u8 {
        match self {
            Self::Low => 1,
            Self::Normal => 2,
            Self::High => 3,
            Self::Critical => 4,
        }
    }

    pub const fn from_value(value: u8) -> Self {
        match value {
            1 => Self::Low,
            2 => Self::Normal,
            3 => Self::High,
            _ => Self::Critical,
        }
    }

    pub const fn escalate(&self) -> Self {
        match self {
            Self::Low => Self::Normal,
            Self::Normal => Self::High,
            Self::High | Self::Critical => Self::Critical,
        }
    }
}

/// Lifecycle status of an intention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum IntentionStatus {
    #[default]
    Active,
    Triggered,
    Fulfilled,
    Cancelled,
    Expired,
    Snoozed,
}

/// Exact-identity pattern for matching trigger event keys.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TriggerPattern {
    Exact(String),
    Contains(String),
    Regex(String),
    AnyOf(Vec<TriggerPattern>),
    AllOf(Vec<TriggerPattern>),
}

impl TriggerPattern {
    pub fn matches(&self, input: &str) -> bool {
        match self {
            Self::Exact(s) => input == s,
            Self::Contains(_) | Self::Regex(_) => false,
            Self::AnyOf(patterns) => patterns.iter().any(|p| p.matches(input)),
            Self::AllOf(patterns) => patterns.iter().all(|p| p.matches(input)),
        }
    }

    pub fn can_fire(&self) -> bool {
        match self {
            Self::Exact(_) => true,
            Self::Contains(_) | Self::Regex(_) => false,
            Self::AnyOf(patterns) => patterns.iter().any(Self::can_fire),
            Self::AllOf(patterns) => patterns.iter().all(Self::can_fire),
        }
    }

    pub fn contains(s: impl Into<String>) -> Self {
        Self::Contains(s.into())
    }
    pub fn exact(s: impl Into<String>) -> Self {
        Self::Exact(s.into())
    }
}

/// Exact-equality pattern for matching declared context handles.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ContextPattern {
    InCodebase(String),
    FilePattern(String),
    TopicActive(String),
    UserMode(String),
    Composite {
        all: Vec<ContextPattern>,
        any: Vec<ContextPattern>,
    },
}

impl ContextPattern {
    pub fn matches(&self, context: &Context) -> bool {
        match self {
            Self::InCodebase(name) => context.project_name.as_deref() == Some(name.as_str()),
            Self::FilePattern(path) => context.active_files.iter().any(|file| file == path),
            Self::TopicActive(topic) => context.active_topics.iter().any(|active| active == topic),
            Self::UserMode(mode) => context.user_mode.as_deref() == Some(mode.as_str()),
            Self::Composite { all, any } => {
                (all.is_empty() || all.iter().all(|p| p.matches(context)))
                    && (any.is_empty() || any.iter().any(|p| p.matches(context)))
            }
        }
    }

    pub fn in_codebase(name: impl Into<String>) -> Self {
        Self::InCodebase(name.into())
    }
    pub fn file_pattern(pattern: impl Into<String>) -> Self {
        Self::FilePattern(pattern.into())
    }
    pub fn topic_active(topic: impl Into<String>) -> Self {
        Self::TopicActive(topic.into())
    }
}

/// Trigger conditions for intentions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum IntentionTrigger {
    TimeBased {
        at: DateTime<Utc>,
    },
    DurationBased {
        after: Duration,
        trigger_at: Option<DateTime<Utc>>,
    },
    EventBased {
        condition: String,
        pattern: TriggerPattern,
    },
    ContextBased {
        context_match: ContextPattern,
    },
    ActivityBased {
        activity: String,
        completion_pattern: TriggerPattern,
    },
    Recurring {
        base: Box<IntentionTrigger>,
        recurrence: RecurrencePattern,
        next_occurrence: Option<DateTime<Utc>>,
    },
    Compound {
        all_of: Vec<IntentionTrigger>,
        any_of: Vec<IntentionTrigger>,
    },
}

impl IntentionTrigger {
    pub const fn at_time(time: DateTime<Utc>) -> Self {
        Self::TimeBased { at: time }
    }

    pub fn after_duration(duration: Duration) -> Self {
        Self::DurationBased {
            after: duration,
            trigger_at: Some(Utc::now() + duration),
        }
    }

    pub fn on_event(condition: impl Into<String>, pattern: TriggerPattern) -> Self {
        Self::EventBased {
            condition: condition.into(),
            pattern,
        }
    }

    pub const fn on_context(context_match: ContextPattern) -> Self {
        Self::ContextBased { context_match }
    }

    pub fn is_triggered(&self, context: &Context, events: &[String]) -> bool {
        self.is_triggered_at(context, events, context.timestamp)
    }

    pub fn is_triggered_at(
        &self,
        context: &Context,
        events: &[String],
        now: DateTime<Utc>,
    ) -> bool {
        match self {
            Self::TimeBased { at } => now >= *at,
            Self::DurationBased { trigger_at, .. } => trigger_at.is_some_and(|t| now >= t),
            Self::EventBased { pattern, .. }
            | Self::ActivityBased {
                completion_pattern: pattern,
                ..
            } => events.iter().any(|e| pattern.matches(e)),
            Self::ContextBased { context_match } => context_match.matches(context),
            Self::Recurring {
                base,
                next_occurrence,
                ..
            } => {
                next_occurrence.is_some_and(|t| now >= t)
                    && base.is_triggered_at(context, events, now)
            }
            Self::Compound { all_of, any_of } => {
                !(all_of.is_empty() && any_of.is_empty())
                    && (all_of.is_empty()
                        || all_of
                            .iter()
                            .all(|t| t.is_triggered_at(context, events, now)))
                    && (any_of.is_empty()
                        || any_of
                            .iter()
                            .any(|t| t.is_triggered_at(context, events, now)))
            }
        }
    }

    pub fn contains_recurrence(&self) -> bool {
        match self {
            Self::Recurring { .. } => true,
            Self::Compound { all_of, any_of } => {
                all_of.iter().chain(any_of).any(Self::contains_recurrence)
            }
            _ => false,
        }
    }

    pub fn re_arm(&mut self, now: DateTime<Utc>) -> bool {
        match self {
            Self::Recurring {
                recurrence,
                next_occurrence,
                ..
            } => {
                let Some(mut next) = *next_occurrence else {
                    let candidate = recurrence.next_occurrence(now);
                    if candidate <= now {
                        return false;
                    }
                    *next_occurrence = Some(candidate);
                    return true;
                };
                if next > now {
                    return false;
                }

                let fixed_seconds = match recurrence {
                    RecurrencePattern::EveryMinutes(m) => m.checked_mul(60).filter(|&v| v > 0),
                    RecurrencePattern::EveryHours(h) => h.checked_mul(3_600).filter(|&v| v > 0),
                    RecurrencePattern::Custom { interval } => {
                        let s = interval.num_seconds();
                        (s > 0).then_some(s)
                    }
                    _ => None,
                };
                if let Some(interval_seconds) = fixed_seconds {
                    let steps = (now - next).num_seconds() / interval_seconds + 1;
                    let Some(candidate) = interval_seconds
                        .checked_mul(steps)
                        .and_then(Duration::try_seconds)
                        .and_then(|adv| next.checked_add_signed(adv))
                    else {
                        return false;
                    };
                    *next_occurrence = Some(candidate);
                    return true;
                }

                for _ in 0..4_096 {
                    if next > now {
                        *next_occurrence = Some(next);
                        return true;
                    }
                    let candidate = recurrence.next_occurrence(next);
                    if candidate <= next {
                        return false;
                    }
                    next = candidate;
                }
                let candidate = recurrence.next_occurrence(now);
                if candidate <= now {
                    return false;
                }
                *next_occurrence = Some(candidate);
                true
            }
            Self::Compound { all_of, any_of } => {
                let mut any = false;
                for t in all_of.iter_mut().chain(any_of.iter_mut()) {
                    any |= t.re_arm(now);
                }
                any
            }
            _ => false,
        }
    }

    pub fn re_arm_triggered(
        &mut self,
        context: &Context,
        events: &[String],
        now: DateTime<Utc>,
    ) -> bool {
        if !self.is_triggered_at(context, events, now) {
            return false;
        }
        match self {
            Self::Recurring { base, .. } => {
                let base_rearmed = base.re_arm_triggered(context, events, now);
                self.re_arm(now) || base_rearmed
            }
            Self::Compound { all_of, any_of } => {
                let mut rearmed = false;
                for trigger in all_of.iter_mut().chain(any_of.iter_mut()) {
                    rearmed |= trigger.re_arm_triggered(context, events, now);
                }
                rearmed
            }
            _ => false,
        }
    }

    pub fn description(&self) -> String {
        match self {
            Self::TimeBased { at } => format!("At {}", at.format("%Y-%m-%d %H:%M")),
            Self::DurationBased { after, .. } => {
                let (hours, minutes) = (after.num_hours(), after.num_minutes() % 60);
                if hours > 0 {
                    format!("In {hours} hours {minutes} minutes")
                } else {
                    format!("In {minutes} minutes")
                }
            }
            Self::EventBased { condition, .. } => format!("When: {condition}"),
            Self::ContextBased { context_match } => match context_match {
                ContextPattern::InCodebase(name) => format!("In {name} codebase"),
                ContextPattern::FilePattern(pattern) => format!("Working on {pattern}"),
                ContextPattern::TopicActive(topic) => format!("Discussing {topic}"),
                ContextPattern::UserMode(mode) => format!("In {mode} mode"),
                ContextPattern::Composite { .. } => "Complex context".to_string(),
            },
            Self::ActivityBased { activity, .. } => format!("After completing: {activity}"),
            Self::Recurring {
                base, recurrence, ..
            } => {
                format!("{} ({})", base.description(), recurrence.description())
            }
            Self::Compound { all_of, any_of } => all_of
                .iter()
                .chain(any_of)
                .map(Self::description)
                .collect::<Vec<_>>()
                .join(" and "),
        }
    }
}

/// Recurrence patterns for recurring intentions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RecurrencePattern {
    EveryMinutes(i64),
    EveryHours(i64),
    Daily {
        hour: u32,
        minute: u32,
    },
    Weekly {
        days: Vec<chrono::Weekday>,
        hour: u32,
        minute: u32,
    },
    Monthly {
        day: u32,
        hour: u32,
        minute: u32,
    },
    Custom {
        interval: Duration,
    },
}

impl RecurrencePattern {
    pub fn next_occurrence(&self, from: DateTime<Utc>) -> DateTime<Utc> {
        let time_or_min = |h: u32, m: u32| {
            chrono::NaiveTime::from_hms_opt(h, m, 0).unwrap_or(chrono::NaiveTime::MIN)
        };
        match self {
            Self::EveryMinutes(mins) => from + Duration::minutes(*mins),
            Self::EveryHours(hours) => from + Duration::hours(*hours),
            Self::Daily { hour, minute } => {
                let dt = from.date_naive().and_time(time_or_min(*hour, *minute));
                let result = DateTime::<Utc>::from_naive_utc_and_offset(dt, Utc);
                if result <= from {
                    result + Duration::days(1)
                } else {
                    result
                }
            }
            Self::Weekly { days, hour, minute } => {
                let mut candidate = from + Duration::days(1);
                for _ in 0..7 {
                    if days.contains(&candidate.weekday()) {
                        let dt = candidate.date_naive().and_time(time_or_min(*hour, *minute));
                        return DateTime::<Utc>::from_naive_utc_and_offset(dt, Utc);
                    }
                    candidate += Duration::days(1);
                }
                from + Duration::days(7)
            }
            Self::Monthly { day, hour, minute } => {
                let (cur_month, cur_year) = (from.month(), from.year());
                let safe_day = (*day).min(28);
                let time = time_or_min(*hour, *minute);
                let target_date = chrono::NaiveDate::from_ymd_opt(cur_year, cur_month, safe_day)
                    .unwrap_or_else(|| from.date_naive());
                let result =
                    DateTime::<Utc>::from_naive_utc_and_offset(target_date.and_time(time), Utc);
                if result <= from {
                    let (next_year, next_month) = if cur_month == 12 {
                        (cur_year + 1, 1)
                    } else {
                        (cur_year, cur_month + 1)
                    };
                    let next_date =
                        chrono::NaiveDate::from_ymd_opt(next_year, next_month, safe_day)
                            .unwrap_or_else(|| from.date_naive());
                    DateTime::<Utc>::from_naive_utc_and_offset(next_date.and_time(time), Utc)
                } else {
                    result
                }
            }
            Self::Custom { interval } => from + *interval,
        }
    }

    pub fn description(&self) -> String {
        match self {
            Self::EveryMinutes(mins) => format!("every {mins} minutes"),
            Self::EveryHours(hours) => format!("every {hours} hours"),
            Self::Daily { hour, minute } => format!("daily at {hour:02}:{minute:02}"),
            Self::Weekly { days, hour, minute } => {
                let day_names: Vec<_> = days.iter().map(|d| format!("{d:?}")).collect();
                format!("every {} at {hour:02}:{minute:02}", day_names.join(", "))
            }
            Self::Monthly { day, hour, minute } => {
                format!("monthly on day {day} at {hour:02}:{minute:02}")
            }
            Self::Custom { interval } => format!("every {} minutes", interval.num_minutes()),
        }
    }
}
