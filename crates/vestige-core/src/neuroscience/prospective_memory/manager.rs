use super::{
    Arc, COMPLETED_INTENTION_RETENTION_DAYS, Context, ContextMonitor,
    DEFAULT_ESCALATION_THRESHOLD_HOURS, Deserialize, Duration, HashMap, Intention, IntentionParser,
    IntentionStatus, MAX_INTENTIONS, MAX_REMINDERS_PER_INTENTION, MIN_REMINDER_INTERVAL_MINUTES,
    Priority, ProspectiveMemoryError, Result, RwLock, RwLockReadGuard, RwLockWriteGuard, Serialize,
    Utc, VecDeque,
};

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
    pub(super) intentions: Arc<RwLock<HashMap<String, Intention>>>,
    pub(super) monitors: Arc<RwLock<Vec<ContextMonitor>>>,
    pub(super) parser: IntentionParser,
    pub(super) config: ProspectiveMemoryConfig,
    pub(super) history: Arc<RwLock<VecDeque<Intention>>>,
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

    pub(super) fn read_intentions(
        &self,
    ) -> Result<RwLockReadGuard<'_, HashMap<String, Intention>>> {
        self.intentions
            .read()
            .map_err(|e| ProspectiveMemoryError::LockPoisoned(e.to_string()))
    }

    pub(super) fn write_intentions(
        &self,
    ) -> Result<RwLockWriteGuard<'_, HashMap<String, Intention>>> {
        self.intentions
            .write()
            .map_err(|e| ProspectiveMemoryError::LockPoisoned(e.to_string()))
    }

    pub(super) fn mutate_intention(&self, id: &str, f: impl FnOnce(&mut Intention)) -> Result<()> {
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
