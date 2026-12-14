//! Prospective memory — trigger-based future intentions ("remember to do X when Y happens").

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use chrono::{DateTime, Datelike, Duration, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;

const MAX_INTENTIONS: usize = 1000;
const DEFAULT_ESCALATION_THRESHOLD_HOURS: i64 = 24;
const MAX_REMINDERS_PER_INTENTION: u32 = 5;
const MIN_REMINDER_INTERVAL_MINUTES: i64 = 30;
const COMPLETED_INTENTION_RETENTION_DAYS: i64 = 30;

/// Errors that can occur in prospective memory operations.
#[derive(Debug, Error)]
pub enum ProspectiveMemoryError {
    #[error("Failed to create intention: {0}")]
    IntentionCreation(String),
    #[error("Intention not found: {0}")]
    NotFound(String),
    #[error("Invalid trigger: {0}")]
    InvalidTrigger(String),
    #[error("Failed to parse intention: {0}")]
    ParseError(String),
    #[error("Lock poisoned: {0}")]
    LockPoisoned(String),
    #[error("Maximum intentions reached ({0})")]
    MaxIntentionsReached(usize),
}

pub type Result<T> = std::result::Result<T, ProspectiveMemoryError>;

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

/// Future intention to be remembered.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Intention {
    pub id: String,
    pub content: String,
    pub trigger: IntentionTrigger,
    pub priority: Priority,
    pub status: IntentionStatus,
    pub created_at: DateTime<Utc>,
    pub deadline: Option<DateTime<Utc>>,
    pub fulfilled_at: Option<DateTime<Utc>>,
    pub reminder_count: u32,
    pub last_reminded_at: Option<DateTime<Utc>>,
    pub notes: Option<String>,
    pub tags: Vec<String>,
    pub related_memories: Vec<String>,
    pub snoozed_until: Option<DateTime<Utc>>,
    pub source: IntentionSource,
}

impl Intention {
    pub fn new(content: impl Into<String>, trigger: IntentionTrigger) -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            content: content.into(),
            trigger,
            priority: Priority::Normal,
            status: IntentionStatus::Active,
            created_at: Utc::now(),
            deadline: None,
            fulfilled_at: None,
            reminder_count: 0,
            last_reminded_at: None,
            notes: None,
            tags: Vec::new(),
            related_memories: Vec::new(),
            snoozed_until: None,
            source: IntentionSource::Api,
        }
    }

    pub fn with_priority(mut self, priority: Priority) -> Self {
        self.priority = priority;
        self
    }

    pub fn with_deadline(mut self, deadline: DateTime<Utc>) -> Self {
        self.deadline = Some(deadline);
        self
    }

    pub fn with_notes(mut self, notes: impl Into<String>) -> Self {
        self.notes = Some(notes.into());
        self
    }

    pub fn with_tags(mut self, tags: Vec<String>) -> Self {
        self.tags = tags;
        self
    }

    pub fn with_related_memory(mut self, memory_id: String) -> Self {
        self.related_memories.push(memory_id);
        self
    }

    pub fn is_overdue(&self) -> bool {
        self.is_overdue_at(Utc::now())
    }
    pub fn is_overdue_at(&self, now: DateTime<Utc>) -> bool {
        self.deadline.is_some_and(|d| now > d)
    }

    pub fn is_deadline_approaching(&self, threshold: Duration) -> bool {
        self.deadline.is_some_and(|d| {
            let now = Utc::now();
            now < d && (d - now) < threshold
        })
    }

    pub fn should_remind(&self) -> bool {
        self.should_remind_at(Utc::now())
    }

    pub fn should_remind_at(&self, now: DateTime<Utc>) -> bool {
        if !matches!(
            self.status,
            IntentionStatus::Active | IntentionStatus::Triggered
        ) {
            return false;
        }
        let recurring = self.trigger.contains_recurrence();
        if !recurring && self.reminder_count >= MAX_REMINDERS_PER_INTENTION {
            return false;
        }
        if self.snoozed_until.is_some_and(|until| now < until) {
            return false;
        }
        if let Some(last) = self.last_reminded_at
            && !recurring
            && (now - last) < Duration::minutes(MIN_REMINDER_INTERVAL_MINUTES)
        {
            return false;
        }
        true
    }

    pub fn mark_triggered(&mut self) {
        self.mark_triggered_at(Utc::now());
    }

    pub fn mark_triggered_at(&mut self, now: DateTime<Utc>) {
        self.reminder_count += 1;
        self.last_reminded_at = Some(now);
        self.status = if self.trigger.re_arm(now) {
            IntentionStatus::Active
        } else {
            IntentionStatus::Triggered
        };
    }

    pub fn mark_triggered_with_context(
        &mut self,
        now: DateTime<Utc>,
        context: &Context,
        events: &[String],
    ) {
        self.reminder_count += 1;
        self.last_reminded_at = Some(now);
        self.status = if self.trigger.re_arm_triggered(context, events, now) {
            IntentionStatus::Active
        } else {
            IntentionStatus::Triggered
        };
    }

    pub fn mark_fulfilled(&mut self) {
        self.status = IntentionStatus::Fulfilled;
        self.fulfilled_at = Some(Utc::now());
    }

    pub fn snooze(&mut self, duration: Duration) {
        self.status = IntentionStatus::Snoozed;
        self.snoozed_until = Some(Utc::now() + duration);
    }

    pub fn wake(&mut self) {
        if self.status == IntentionStatus::Snoozed {
            self.status = IntentionStatus::Active;
            self.snoozed_until = None;
        }
    }

    pub fn effective_priority(&self) -> Priority {
        if self.is_overdue() {
            return Priority::Critical;
        }
        if self.is_deadline_approaching(Duration::hours(1)) {
            self.priority.escalate().escalate()
        } else if self.is_deadline_approaching(Duration::hours(DEFAULT_ESCALATION_THRESHOLD_HOURS))
        {
            self.priority.escalate()
        } else {
            self.priority
        }
    }
}

/// Provenance of an intention.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum IntentionSource {
    Api,
    NaturalLanguage {
        original_text: String,
        confidence: f64,
    },
    Inferred {
        trigger: String,
        confidence: f64,
    },
    Imported {
        source: String,
    },
}

/// Current context for trigger matching.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Context {
    pub timestamp: DateTime<Utc>,
    pub project_name: Option<String>,
    pub project_path: Option<String>,
    pub active_files: Vec<String>,
    pub active_topics: Vec<String>,
    pub user_mode: Option<String>,
    pub recent_events: Vec<String>,
    pub mentioned_entities: Vec<String>,
    pub conversation_context: Option<String>,
}

impl Default for Context {
    fn default() -> Self {
        Self {
            timestamp: Utc::now(),
            project_name: None,
            project_path: None,
            active_files: Vec::new(),
            active_topics: Vec::new(),
            user_mode: None,
            recent_events: Vec::new(),
            mentioned_entities: Vec::new(),
            conversation_context: None,
        }
    }
}

impl Context {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_project(mut self, name: impl Into<String>, path: impl Into<String>) -> Self {
        self.project_name = Some(name.into());
        self.project_path = Some(path.into());
        self
    }

    pub fn with_file(mut self, file: impl Into<String>) -> Self {
        self.active_files.push(file.into());
        self
    }

    pub fn with_topic(mut self, topic: impl Into<String>) -> Self {
        self.active_topics.push(topic.into());
        self
    }

    pub fn with_mode(mut self, mode: impl Into<String>) -> Self {
        self.user_mode = Some(mode.into());
        self
    }

    pub fn with_event(mut self, event: impl Into<String>) -> Self {
        self.recent_events.push(event.into());
        self
    }

    pub fn with_entity(mut self, entity: impl Into<String>) -> Self {
        self.mentioned_entities.push(entity.into());
        self
    }
}

/// Context monitor snapshot for checking triggers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextMonitor {
    pub active_intentions: Vec<String>,
    pub current_context: Context,
    pub last_check: DateTime<Utc>,
}

impl Default for ContextMonitor {
    fn default() -> Self {
        Self {
            active_intentions: Vec::new(),
            current_context: Context::new(),
            last_check: Utc::now(),
        }
    }
}

impl ContextMonitor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn update_context(&mut self, context: Context) {
        self.current_context = context;
        self.last_check = Utc::now();
    }
}

/// Natural-language parser for simple reminder/intention expressions.
pub struct IntentionParser {
    time_keywords: HashMap<String, Duration>,
}

impl Default for IntentionParser {
    fn default() -> Self {
        Self::new()
    }
}

impl IntentionParser {
    pub fn new() -> Self {
        let time_keywords = [
            ("in a minute", Duration::minutes(1)),
            ("in 5 minutes", Duration::minutes(5)),
            ("in 10 minutes", Duration::minutes(10)),
            ("in 15 minutes", Duration::minutes(15)),
            ("in 30 minutes", Duration::minutes(30)),
            ("in an hour", Duration::hours(1)),
            ("in 2 hours", Duration::hours(2)),
            ("tomorrow", Duration::hours(24)),
            ("next week", Duration::days(7)),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        Self { time_keywords }
    }

    pub fn parse(&self, text: &str) -> Result<Intention> {
        let text_lower = text.to_lowercase();
        let (trigger, content) = self.extract_trigger_and_content(&text_lower, text, 0)?;
        let mut intention = Intention::new(content, trigger);
        intention.source = IntentionSource::NaturalLanguage {
            original_text: text.to_string(),
            confidence: 0.7,
        };
        if ["urgent", "important", "critical", "asap"]
            .iter()
            .any(|kw| text_lower.contains(kw))
        {
            intention.priority = Priority::High;
        }
        Ok(intention)
    }

    fn extract_trigger_and_content(
        &self,
        text_lower: &str,
        original: &str,
        depth: usize,
    ) -> Result<(IntentionTrigger, String)> {
        if depth >= 5 {
            return Err(ProspectiveMemoryError::ParseError(
                "Recurrence nesting exceeds five levels".into(),
            ));
        }

        if let Some((recurrence, interval, start, end)) = Self::parse_recurrence(original) {
            let without_recurrence = format!(
                "{}{}",
                original.get(..start).unwrap_or(""),
                original.get(end..).unwrap_or("")
            );
            let cleaned = Self::clean_intention_content(&without_recurrence);
            let next = Utc::now().checked_add_signed(interval).ok_or_else(|| {
                ProspectiveMemoryError::ParseError("Recurrence exceeds timestamp range".into())
            })?;
            let base = self
                .extract_trigger_and_content(
                    &without_recurrence.to_lowercase(),
                    &without_recurrence,
                    depth + 1,
                )
                .map(|(trigger, _)| trigger)
                .or_else(|error| {
                    if Self::parse_recurrence(&without_recurrence).is_some() {
                        Err(error)
                    } else {
                        Ok(IntentionTrigger::TimeBased { at: next })
                    }
                })?;
            return Ok((
                IntentionTrigger::Recurring {
                    base: Box::new(base),
                    recurrence,
                    next_occurrence: Some(next),
                },
                cleaned,
            ));
        }

        if let Some(when_byte_idx) = text_lower.find(" when ") {
            let when_char_idx = text_lower
                .get(..when_byte_idx)
                .map_or(0, |s| s.chars().count());
            let skip_len = if text_lower.starts_with("remind me to ") {
                13
            } else if text_lower.starts_with("remind me ") {
                10
            } else {
                0
            };
            let content_part: String = original
                .chars()
                .skip(skip_len)
                .take(when_char_idx.saturating_sub(skip_len))
                .collect();
            let condition_part: String = original.chars().skip(when_char_idx + 6).collect();
            return Ok((
                IntentionTrigger::EventBased {
                    condition: condition_part.clone(),
                    pattern: TriggerPattern::exact(&condition_part),
                },
                content_part,
            ));
        }

        for (keyword, duration) in &self.time_keywords {
            if text_lower.contains(keyword) {
                return Ok((
                    IntentionTrigger::after_duration(*duration),
                    Self::extract_content(original, keyword),
                ));
            }
        }

        let at_idx = original
            .as_bytes()
            .windows(4)
            .position(|w| matches!(w, [b' ', b'a' | b'A', b't' | b'T', b' ']));
        if let Some(idx) = at_idx
            && let Some(part0) = original.get(..idx)
        {
            let part0_lower = part0.to_lowercase();
            let skip_len = if part0_lower.starts_with("remind me to ") {
                13
            } else if part0_lower.starts_with("remind me ") {
                10
            } else {
                0
            };
            let content: String = part0.chars().skip(skip_len).collect();
            return Ok((
                IntentionTrigger::after_duration(Duration::hours(1)),
                content,
            ));
        }

        for (prefix, char_len) in [
            ("i should ", 9),
            ("i need to ", 10),
            ("don't forget to ", 16),
            ("remember to ", 12),
        ] {
            if text_lower.starts_with(prefix) {
                let content: String = original.chars().skip(char_len).collect();
                if let Some(entity) = Self::extract_entity(text_lower) {
                    return Ok((
                        IntentionTrigger::EventBased {
                            condition: format!("Meeting or conversation with {entity}"),
                            pattern: TriggerPattern::exact(&entity),
                        },
                        content,
                    ));
                }
                return Ok((
                    IntentionTrigger::after_duration(Duration::hours(1)),
                    content,
                ));
            }
        }

        Err(ProspectiveMemoryError::ParseError(
            "Could not parse intention from text".to_string(),
        ))
    }

    fn parse_recurrence(original: &str) -> Option<(RecurrencePattern, Duration, usize, usize)> {
        let lower = original.to_ascii_lowercase();
        for (phrase, minutes) in [
            ("every fortnight", 20_160_i64),
            ("fortnightly", 20_160_i64),
            ("every two weeks", 20_160_i64),
            ("every other week", 20_160_i64),
            ("every 2 weeks", 20_160_i64),
            ("every week", 10_080_i64),
            ("weekly", 10_080_i64),
            ("every day", 1_440_i64),
            ("daily", 1_440_i64),
            ("every hour", 60_i64),
            ("hourly", 60_i64),
        ] {
            if let Some(start) = lower.find(phrase) {
                return Some((
                    RecurrencePattern::EveryMinutes(minutes),
                    Duration::minutes(minutes),
                    start,
                    start + phrase.len(),
                ));
            }
        }

        let mut search_from = 0;
        while let Some(relative) = lower.get(search_from..).and_then(|s| s.find("every ")) {
            let start = search_from + relative;
            let number_start = start + "every ".len();
            let Some(tail) = lower.get(number_start..) else {
                break;
            };
            let digit_count = tail.bytes().take_while(u8::is_ascii_digit).count();
            if digit_count == 0 {
                search_from = number_start;
                continue;
            }
            let amount = tail.get(..digit_count)?.parse::<i64>().ok()?;
            if amount <= 0 {
                return None;
            }
            let unit_start = number_start + digit_count;
            let raw_unit = lower.get(unit_start..)?;
            let unit_tail = raw_unit.trim_start();
            let whitespace = raw_unit.len() - unit_tail.len();

            // hardcode-scan: closed-class (relative time unit words)
            let matched_unit = [
                ("minutes", 1_i64),
                ("minute", 1),
                ("hours", 60),
                ("hour", 60),
                ("days", 1_440),
                ("day", 1_440),
                ("weeks", 10_080),
                ("week", 10_080),
                ("fortnights", 20_160),
                ("fortnight", 20_160),
            ]
            .into_iter()
            .find(|(unit, _)| unit_tail.starts_with(unit));

            let Some((unit_str, mult)) = matched_unit else {
                search_from = number_start;
                continue;
            };
            let minutes = amount.checked_mul(mult)?;
            if !(1..=5_256_000).contains(&minutes) {
                return None;
            }
            let interval = Duration::try_minutes(minutes)?;
            let end = unit_start + whitespace + unit_str.len();
            return Some((
                RecurrencePattern::EveryMinutes(minutes),
                interval,
                start,
                end,
            ));
        }
        None
    }

    fn clean_intention_content(text: &str) -> String {
        let mut cleaned = text.trim().to_string();
        let lower = cleaned.to_ascii_lowercase();
        for prefix in ["remind me to ", "remind me ", "remember to "] {
            if lower.starts_with(prefix) {
                cleaned = cleaned.get(prefix.len()..).unwrap_or("").trim().to_string();
                break;
            }
        }
        cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    fn extract_content(original: &str, keyword: &str) -> String {
        original
            .replace(keyword, "")
            .replace(&keyword.to_uppercase(), "")
            .replace("remind me to ", "")
            .replace("Remind me to ", "")
            .replace("remind me ", "")
            .replace("Remind me ", "")
            .trim()
            .to_string()
    }

    fn extract_entity(text_lower: &str) -> Option<String> {
        for pattern in ["tell ", "ask ", "with ", "to "] {
            if let Some(idx) = text_lower.find(pattern)
                && let Some(after) = text_lower.get(idx + pattern.len()..)
                && let Some((entity, _)) = after.split_once(' ')
                && !matches!(entity, "the" | "a" | "an" | "about" | "to" | "for")
            {
                return Some(entity.to_string());
            }
        }
        None
    }
}

/// Configuration for the prospective memory system.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProspectiveMemoryConfig {
    pub max_intentions: usize,
    pub enable_escalation: bool,
    pub escalation_threshold_hours: i64,
    pub max_reminders: u32,
    pub min_reminder_interval_minutes: i64,
    pub auto_expire: bool,
    pub completed_retention_days: i64,
}

impl Default for ProspectiveMemoryConfig {
    fn default() -> Self {
        Self {
            max_intentions: MAX_INTENTIONS,
            enable_escalation: true,
            escalation_threshold_hours: DEFAULT_ESCALATION_THRESHOLD_HOURS,
            max_reminders: MAX_REMINDERS_PER_INTENTION,
            min_reminder_interval_minutes: MIN_REMINDER_INTERVAL_MINUTES,
            auto_expire: true,
            completed_retention_days: COMPLETED_INTENTION_RETENTION_DAYS,
        }
    }
}

/// Prospective memory engine managing active, triggered, and fulfilled intentions.
pub struct ProspectiveMemory {
    intentions: Arc<RwLock<HashMap<String, Intention>>>,
    monitors: Arc<RwLock<Vec<ContextMonitor>>>,
    parser: IntentionParser,
    config: ProspectiveMemoryConfig,
    history: Arc<RwLock<VecDeque<Intention>>>,
}

impl Default for ProspectiveMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl ProspectiveMemory {
    pub fn new() -> Self {
        Self::with_config(ProspectiveMemoryConfig::default())
    }

    pub fn with_config(config: ProspectiveMemoryConfig) -> Self {
        Self {
            intentions: Arc::new(RwLock::new(HashMap::new())),
            monitors: Arc::new(RwLock::new(vec![ContextMonitor::new()])),
            parser: IntentionParser::new(),
            config,
            history: Arc::new(RwLock::new(VecDeque::new())),
        }
    }

    pub fn config(&self) -> &ProspectiveMemoryConfig {
        &self.config
    }

    fn read_intentions(&self) -> Result<RwLockReadGuard<'_, HashMap<String, Intention>>> {
        self.intentions
            .read()
            .map_err(|e| ProspectiveMemoryError::LockPoisoned(e.to_string()))
    }

    fn write_intentions(&self) -> Result<RwLockWriteGuard<'_, HashMap<String, Intention>>> {
        self.intentions
            .write()
            .map_err(|e| ProspectiveMemoryError::LockPoisoned(e.to_string()))
    }

    fn mutate_intention(&self, id: &str, f: impl FnOnce(&mut Intention)) -> Result<()> {
        let mut intentions = self.write_intentions()?;
        let intention = intentions
            .get_mut(id)
            .ok_or_else(|| ProspectiveMemoryError::NotFound(id.to_string()))?;
        f(intention);
        Ok(())
    }

    pub fn create_intention(&self, intention: Intention) -> Result<String> {
        let mut intentions = self.write_intentions()?;
        if intentions.len() >= self.config.max_intentions {
            return Err(ProspectiveMemoryError::MaxIntentionsReached(
                self.config.max_intentions,
            ));
        }
        let id = intention.id.clone();
        intentions.insert(id.clone(), intention);
        Ok(id)
    }

    pub fn create_from_text(&self, text: &str) -> Result<String> {
        self.create_intention(self.parser.parse(text)?)
    }

    pub fn get_intention(&self, id: &str) -> Result<Option<Intention>> {
        Ok(self.read_intentions()?.get(id).cloned())
    }

    pub fn get_active_intentions(&self) -> Result<Vec<Intention>> {
        Ok(self
            .read_intentions()?
            .values()
            .filter(|i| {
                matches!(
                    i.status,
                    IntentionStatus::Active | IntentionStatus::Triggered
                )
            })
            .cloned()
            .collect())
    }

    pub fn get_by_priority(&self, min_priority: Priority) -> Result<Vec<Intention>> {
        let mut result: Vec<_> = self
            .read_intentions()?
            .values()
            .filter(|i| {
                matches!(
                    i.status,
                    IntentionStatus::Active | IntentionStatus::Triggered
                ) && i.effective_priority() >= min_priority
            })
            .cloned()
            .collect();
        result.sort_by_key(|i| std::cmp::Reverse(i.effective_priority()));
        Ok(result)
    }

    pub fn get_overdue(&self) -> Result<Vec<Intention>> {
        Ok(self
            .read_intentions()?
            .values()
            .filter(|i| {
                matches!(
                    i.status,
                    IntentionStatus::Active | IntentionStatus::Triggered
                ) && i.is_overdue()
            })
            .cloned()
            .collect())
    }

    pub fn check_triggers(&self, context: &Context) -> Result<Vec<Intention>> {
        let mut intentions = self.write_intentions()?;
        let mut triggered = Vec::new();
        let now = context.timestamp;

        for intention in intentions.values_mut() {
            if intention.status != IntentionStatus::Active {
                if intention.status == IntentionStatus::Snoozed
                    && intention.snoozed_until.is_some_and(|until| now >= until)
                {
                    intention.wake();
                } else {
                    continue;
                }
            }

            let mut just_triggered = false;
            if intention
                .trigger
                .is_triggered_at(context, &context.recent_events, now)
                && intention.should_remind_at(now)
            {
                intention.mark_triggered_with_context(now, context, &context.recent_events);
                triggered.push(intention.clone());
                just_triggered = true;
            }

            if self.config.auto_expire && intention.is_overdue_at(now) && !just_triggered {
                intention.status = IntentionStatus::Expired;
            }
        }

        triggered.sort_by_key(|i| std::cmp::Reverse(i.effective_priority()));
        Ok(triggered)
    }

    #[allow(
        clippy::needless_pass_by_value,
        reason = "public signature takes owned Context while monitor update consumes a clone before trigger evaluation"
    )]
    pub fn update_context(&self, context: Context) -> Result<Vec<Intention>> {
        {
            let mut monitors = self
                .monitors
                .write()
                .map_err(|e| ProspectiveMemoryError::LockPoisoned(e.to_string()))?;
            if let Some(monitor) = monitors.first_mut() {
                monitor.update_context(context.clone());
            }
        }
        self.check_triggers(&context)
    }

    pub fn fulfill(&self, id: &str) -> Result<()> {
        let mut intentions = self.write_intentions()?;
        let intention = intentions
            .get_mut(id)
            .ok_or_else(|| ProspectiveMemoryError::NotFound(id.to_string()))?;
        intention.mark_fulfilled();
        let fulfilled = intention.clone();

        let mut history = self
            .history
            .write()
            .map_err(|e| ProspectiveMemoryError::LockPoisoned(e.to_string()))?;
        history.push_back(fulfilled);

        let retention_window = Duration::try_days(self.config.completed_retention_days)
            .unwrap_or_else(|| Duration::days(30));
        let cutoff = Utc::now() - retention_window;
        while history
            .front()
            .is_some_and(|i| i.fulfilled_at.unwrap_or(i.created_at) < cutoff)
        {
            history.pop_front();
        }
        Ok(())
    }

    pub fn snooze(&self, id: &str, duration: Duration) -> Result<()> {
        self.mutate_intention(id, |i| i.snooze(duration))
    }

    pub fn cancel(&self, id: &str) -> Result<()> {
        self.mutate_intention(id, |i| i.status = IntentionStatus::Cancelled)
    }

    pub fn set_priority(&self, id: &str, priority: Priority) -> Result<()> {
        self.mutate_intention(id, |i| i.priority = priority)
    }

    pub fn stats(&self) -> Result<IntentionStats> {
        let intentions = self.read_intentions()?;
        let history = self
            .history
            .read()
            .map_err(|e| ProspectiveMemoryError::LockPoisoned(e.to_string()))?;

        let mut total_active = 0;
        let mut triggered = 0;
        let mut overdue = 0;
        let mut high_priority = 0;
        for i in intentions.values() {
            if i.status == IntentionStatus::Active {
                total_active += 1;
            } else if i.status == IntentionStatus::Triggered {
                triggered += 1;
            }
            if i.is_overdue() {
                overdue += 1;
            }
            if matches!(
                i.status,
                IntentionStatus::Active | IntentionStatus::Triggered
            ) && i.effective_priority() >= Priority::High
            {
                high_priority += 1;
            }
        }
        Ok(IntentionStats {
            total_active,
            triggered,
            overdue,
            fulfilled_lifetime: history.len(),
            high_priority,
        })
    }

    pub fn cleanup(&self) -> Result<usize> {
        let mut intentions = self.write_intentions()?;
        let before = intentions.len();
        intentions.retain(|_, i| {
            matches!(
                i.status,
                IntentionStatus::Active | IntentionStatus::Triggered | IntentionStatus::Snoozed
            )
        });
        Ok(before - intentions.len())
    }

    pub fn get_history(&self, limit: usize) -> Result<Vec<Intention>> {
        let history = self
            .history
            .read()
            .map_err(|e| ProspectiveMemoryError::LockPoisoned(e.to_string()))?;
        Ok(history.iter().rev().take(limit).cloned().collect())
    }
}

/// Summary statistics across prospective intentions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntentionStats {
    pub total_active: usize,
    pub triggered: usize,
    pub overdue: usize,
    pub fulfilled_lifetime: usize,
    pub high_priority: usize,
}
