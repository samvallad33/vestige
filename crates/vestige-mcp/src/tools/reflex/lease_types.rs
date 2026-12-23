//! Shared Execution Lease wire structs and verdict types.

use std::path::Path;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExecutionLease {
    pub id: String,
    pub active: bool,
    #[serde(default)]
    pub halted: bool,
    #[serde(default)]
    pub halt_reason: Option<String>,
    #[serde(default)]
    pub session_filter: Option<String>,
    #[serde(default)]
    pub allowed_paths: Vec<String>,
    #[serde(default)]
    pub denied_paths: Vec<String>,
    #[serde(default)]
    pub denied_command_patterns: Vec<String>,
    #[serde(default)]
    pub mutex_command_patterns: Vec<String>,
    #[serde(default)]
    pub mutex_ttl_secs: Option<i64>,
    #[serde(default)]
    pub max_tool_calls_per_turn: Option<u32>,
    #[serde(default)]
    pub max_identical_failures: Option<u32>,
    #[serde(default)]
    pub expires_at: Option<i64>,
    #[serde(default)]
    pub updated_at: i64,
}

impl ExecutionLease {
    pub fn is_live(&self, now: i64, session: &str) -> bool {
        self.active
            && self.expires_at.is_none_or(|exp| now < exp)
            && self
                .session_filter
                .as_deref()
                .is_none_or(|f| f.is_empty() || f == session)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct SteerDirective {
    pub id: String,
    pub message: String,
    #[serde(default)]
    pub halt: bool,
    #[serde(default)]
    pub session_filter: Option<String>,
    pub created_at: i64,
    #[serde(default)]
    pub delivered_sessions: Vec<String>,
}

impl SteerDirective {
    pub(super) fn pending_for(&self, session: &str) -> bool {
        self.session_filter
            .as_deref()
            .is_none_or(|f| f.is_empty() || f == session)
            && !self.delivered_sessions.iter().any(|s| s == session)
    }

    pub(super) fn halt_line(&self) -> String {
        format!(
            "Vestige Execution Lease [OWNER HALT {}]: {}",
            self.id, self.message
        )
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct SteerQueue {
    #[serde(default)]
    pub items: Vec<SteerDirective>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct CommandMutex {
    pub session: String,
    pub pattern: String,
    pub command_preview: String,
    pub acquired_at: i64,
    pub expires_at: i64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LeaseVerdict {
    pub deny_reason: Option<String>,
    pub halt_loop: bool,
}

impl LeaseVerdict {
    pub(super) fn deny(reason: impl Into<String>, halt_loop: bool) -> Self {
        Self {
            deny_reason: Some(reason.into()),
            halt_loop,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PreToolCheck<'a> {
    pub data_dir: &'a Path,
    pub session: &'a str,
    pub is_edit: bool,
    pub is_shell: bool,
    pub file: &'a str,
    pub extra_files: &'a [String],
    pub has_dynamic_write: bool,
    pub command: &'a str,
    pub tool_calls_this_turn: u32,
    pub last_fail_key: &'a str,
    pub consecutive_same_fail: u32,
    pub current_fail_key: &'a str,
}

#[derive(Clone, Copy, Debug)]
pub struct PostBatchCheck<'a> {
    pub data_dir: &'a Path,
    pub session: &'a str,
    pub tool_calls_this_turn: u32,
    pub consecutive_same_fail: u32,
    pub last_fail_key: &'a str,
}
