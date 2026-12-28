//! Prospective memory — trigger-based future intentions ("remember to do X when Y happens").

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use chrono::{DateTime, Datelike, Duration, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;

#[path = "prospective_memory/intention.rs"]
mod intention;
#[path = "prospective_memory/manager.rs"]
mod manager;
#[path = "prospective_memory/parser.rs"]
mod parser;
#[path = "prospective_memory/trigger.rs"]
mod trigger;
pub use intention::*;
pub use manager::*;
pub use parser::*;
pub use trigger::*;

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
