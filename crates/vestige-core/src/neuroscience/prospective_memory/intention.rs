use super::{
    DEFAULT_ESCALATION_THRESHOLD_HOURS, DateTime, Deserialize, Duration, IntentionStatus,
    IntentionTrigger, MAX_REMINDERS_PER_INTENTION, MIN_REMINDER_INTERVAL_MINUTES, Priority,
    Serialize, Utc, Uuid,
};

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
