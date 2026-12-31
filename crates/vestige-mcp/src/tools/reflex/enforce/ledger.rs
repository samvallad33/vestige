use super::*;

pub(in crate::tools::reflex) const CONTEXT_CAP: usize = 10_000;

pub(super) const PERMIT_TTL_SECS: i64 = 15 * 60;

pub(super) const MAX_CITATIONS: usize = 32;

pub(super) const STOP_ERRORS: &[&str] = &[
    "rate_limit",
    "overloaded",
    "authentication_failed",
    "oauth_org_not_allowed",
    "account_on_hold",
    "billing_error",
    "invalid_request",
    "model_not_found",
    "server_error",
    "max_output_tokens",
    "cloud_credential_error",
    "unknown",
];

pub(super) const HANDLE_KEYS: &[&str] =
    &["handle", "to", "source", "source_id", "target", "target_id"];

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub(in crate::tools::reflex) struct Permit {
    pub id: String,
    pub command: String,
    #[serde(default)]
    pub command_hash: String,
    pub session: String,
    pub expires: i64,
    pub consumed: bool,
    #[serde(default)]
    pub consumed_call: String,
    /// Signature of the grant line, so a copy of that line cannot grant a second time.
    #[serde(default)]
    pub grant: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub(in crate::tools::reflex) struct Unpaired {
    pub sig: String,
    pub agent: String,
    pub command: String,
    pub exit_code: i64,
    pub turn: u32,
    #[serde(default)]
    pub repo_root: String,
    #[serde(default)]
    pub cause_ids: Vec<String>,
    #[serde(default)]
    pub shown_cause_ids: Vec<String>,
    #[serde(default)]
    pub last_error: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub(in crate::tools::reflex) struct Intention {
    pub id: String,
    pub tags: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub(in crate::tools::reflex) struct StopSnap {
    pub error: String,
    pub files: Vec<String>,
    pub turn: u32,
    pub told: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::tools::reflex) struct FileEffectSnapshot {
    pub rel_path: String,
    pub abs_path: String,
    pub blake3_hex: String,
    pub bytes: Vec<u8>,
    pub file_len: u64,
    pub file_mtime: Option<std::time::SystemTime>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub(in crate::tools::reflex) struct TurnLedger {
    pub pending: Vec<String>,
    pub pending_agent: String,
    pub stop_blocks: u32,
    pub unreceipted: Vec<String>,
    pub unpaired: Vec<Unpaired>,
    pub scopes_seen: Vec<String>,
    pub handles_told: Vec<String>,
    pub edited: Vec<String>,
    pub saved: Vec<String>,
    /// The repos each path in `edited` is relative to, recorded while the full path was known.
    /// More than one when the same relative path is owed in several repos.
    #[serde(default)]
    pub edited_roots: BTreeMap<String, Vec<String>>,
    /// The repo each commit in `unreceipted` was made in.
    #[serde(default)]
    pub commit_roots: BTreeMap<String, String>,
    pub intentions: Vec<Intention>,
    pub stop_failure: Option<StopSnap>,
    #[serde(default)]
    pub gates: Vec<String>,
    #[serde(default)]
    pub commits: Vec<crate::commit_receipt::CommitFacts>,
    #[serde(default)]
    pub receipt_gaps: Vec<(String, Vec<String>)>,
    #[serde(default)]
    pub instruction_checked: bool,
    #[serde(default)]
    pub last_prompt: String,
    #[serde(default)]
    pub tool_calls_this_turn: u32,
    #[serde(default)]
    pub last_fail_key: String,
    #[serde(default)]
    pub consecutive_same_fail: u32,
    #[serde(default)]
    pub repeated_failure: super::super::spiral::RepeatedFailure,
    #[serde(default)]
    pub spiral_stage: u8,
    #[serde(default)]
    pub spiral_sig: String,
    #[serde(default)]
    pub fenced_files: Vec<String>,
    #[serde(default)]
    pub captured_prompt_hashes: Vec<String>,
    #[serde(default)]
    pub completed_tools: Vec<String>,
    #[serde(skip)]
    pub pending_steer_halt: Option<String>,
    #[serde(default)]
    pub omitted_rule_ids: Vec<String>,
    #[serde(default)]
    pub storage_error_pending: Option<String>,
    #[serde(default)]
    pub labile_anchors: Vec<String>,
    #[serde(default)]
    pub quarantined_subagent_error: Option<String>,
    #[serde(default)]
    pub quarantined_subagent_ids: Vec<String>,
    #[serde(default)]
    pub researched: Vec<String>,
    #[serde(default)]
    pub research_saved: bool,
    #[serde(default)]
    pub head_before_turn: String,
    #[serde(default)]
    pub turn_started_ms: i64,
    #[serde(default)]
    pub last_executed_tests: usize,
    #[serde(default)]
    pub last_shell_exit_code: i32,
    #[serde(default)]
    pub last_test_stdout: String,
    #[serde(default)]
    pub agent_stop_blocks: HashMap<String, u32>,
    #[serde(skip)]
    pub effect_snapshots: HashMap<String, FileEffectSnapshot>,
    #[serde(default)]
    pub rejected_disk_debts: Vec<(String, String)>,
    #[serde(default)]
    pub subagent_stopped_with_debt: Vec<String>,
    #[serde(default)]
    pub require_causal_walk_this_turn: bool,
    #[serde(default)]
    pub causal_walk_satisfied_this_turn: bool,
    #[serde(default)]
    pub causal_walk_empty_this_turn: bool,
    #[serde(default)]
    pub research_required_before_edit: bool,
    #[serde(default)]
    pub subagents_spawned_this_turn: u32,
    #[serde(default)]
    pub spawned_subagent_ids: Vec<String>,
    #[serde(skip)]
    pub pending_subagent_reservations: u32,
    #[serde(skip)]
    pub last_proactive_injections: Vec<super::proactive::ProactiveInjection>,
    #[serde(default)]
    pub touched_repo_roots: Vec<String>,
    #[serde(default)]
    pub amnesia_guard: bool,
    #[serde(default)]
    pub contract_drift_files: Vec<String>,
    #[serde(default)]
    pub last_green_code_hash: String,
    #[serde(default)]
    pub last_green_test_hash: String,
    #[serde(default)]
    pub active_file_leases: BTreeMap<String, (String, i64)>,
    #[serde(default)]
    pub reads_without_walk_by_target: BTreeMap<String, u32>,
    #[serde(default)]
    pub unwalked_reads_total: u32,
    #[serde(default)]
    pub in_flight_reads: Vec<(String, String, i64)>,
    #[serde(default)]
    pub walked_targets: Vec<String>,
    #[serde(default)]
    pub external_fails_without_research: u32,
    #[serde(default)]
    pub last_external_fail_sig: String,
}

impl TurnLedger {
    pub(in crate::tools::reflex) fn begin_turn(&mut self) {
        // Carry unpaid debts (`edited`, `saved`, `unpaired`, `unreceipted`, `commits`,
        // `receipt_gaps`) across new prompts so a second prompt cannot silently erase them.
        self.pending.clear();
        self.stop_blocks = 0;
        self.agent_stop_blocks.clear();
        if self.researched.is_empty() {
            self.research_saved = false;
        }
        self.head_before_turn.clear();
        self.turn_started_ms = chrono::Utc::now().timestamp_millis();
        if self.unreceipted.is_empty() {
            self.gates.clear();
        }
        self.last_prompt.clear();
        self.tool_calls_this_turn = 0;
        self.reset_spiral_state();
        self.completed_tools.clear();
        self.last_executed_tests = 0;
        self.last_shell_exit_code = 0;
        self.last_test_stdout.clear();
        self.pending_steer_halt = None;
        self.require_causal_walk_this_turn = false;
        self.causal_walk_satisfied_this_turn = false;
        self.causal_walk_empty_this_turn = false;
        self.reads_without_walk_by_target.clear();
        self.unwalked_reads_total = 0;
        self.in_flight_reads.clear();
        self.external_fails_without_research = 0;
        self.last_external_fail_sig.clear();
        self.research_required_before_edit = false;
        if !self.researched.is_empty() {
            self.research_required_before_edit = false;
        }
        self.subagents_spawned_this_turn = 0;
        self.spawned_subagent_ids.clear();
        self.pending_subagent_reservations = 0;
        if self.quarantined_subagent_ids.is_empty() {
            self.quarantined_subagent_error = None;
        }
    }

    /// Records the repo of an edit. Call before the path leaves `saved`: a path that was
    /// already paid for starts its list of repos over.
    pub(super) fn note_edit_root(&mut self, path: &str, root: Option<String>) {
        if self.saved.iter().any(|sv| path_matches_covered(path, sv)) {
            self.edited_roots.remove(path);
        }
        if let Some(root) = root {
            push_unique(
                self.edited_roots.entry(path.to_string()).or_default(),
                &root,
            );
        }
    }

    /// Whether a memory naming `path` in `repo` pays its debt: removes matching repos from
    /// `edited_roots` and returns true only once every repo the path was edited in is paid.
    /// With no repo recorded the cwd stands in. A call that names no repo pays nothing.
    pub(super) fn pay_edit_root(&mut self, path: &str, repo: Option<&str>, cwd: &str) -> bool {
        let Some(repo) = repo else {
            return false;
        };
        let tag = [format!("git-root:{repo}")];
        if let Some(roots) = self.edited_roots.get_mut(path)
            && !roots.is_empty()
        {
            roots.retain(|root| !RepoScope::new(root).matches(&tag));
            if roots.is_empty() {
                self.edited_roots.remove(path);
                return true;
            }
            return false;
        }
        RepoScope::new(cwd).matches(&tag)
    }

    pub(super) fn reset_spiral_state(&mut self) {
        self.last_fail_key.clear();
        self.consecutive_same_fail = 0;
        self.repeated_failure = super::super::spiral::RepeatedFailure::default();
        self.spiral_stage = 0;
        self.spiral_sig.clear();
    }

    /// Counts a failure for Anti-Spiral. Returns what to tell the agent once it is going in circles.
    pub(super) fn count_repeated_failure(&mut self, fail_key: &str, inp: &Input) -> Option<String> {
        let output = format!("{}\n{}\n{}", inp.error, inp.stderr, inp.stdout);
        let count = self.repeated_failure.record(fail_key, &output);
        if !self.repeated_failure.is_locked() {
            return None;
        }
        self.spiral_stage = 1;
        self.spiral_sig = fail_key.to_string();
        Some(format!(
            "Vestige Anti-Spiral [Stage 1]: `{fail_key}` has now ended in the same failure {count} times. The edits in between did not change it. Call `retrotrace` or `exhume` before running it again."
        ))
    }

    pub(super) fn bump_failure_counters(&mut self, fail_key: &str) {
        if self.last_fail_key == fail_key {
            self.consecutive_same_fail = self.consecutive_same_fail.saturating_add(1);
        } else {
            self.last_fail_key.clear();
            self.last_fail_key.push_str(fail_key);
            self.consecutive_same_fail = 1;
        }
    }

    pub(in crate::tools::reflex) fn has_persisted_state(&self) -> bool {
        !self.pending.is_empty()
            || !self.unpaired.is_empty()
            || !self.unreceipted.is_empty()
            || !self.receipt_gaps.is_empty()
            || !self.commits.is_empty()
            || !self.gates.is_empty()
            || !self.head_before_turn.is_empty()
            || !self.intentions.is_empty()
            || !self.edited.is_empty()
            || !self.saved.is_empty()
            || self.stop_blocks > 0
            || !self.agent_stop_blocks.is_empty()
            || self.spiral_stage > 0
            || !self.repeated_failure.is_empty()
            || self.consecutive_same_fail > 0
            || !self.last_fail_key.is_empty()
            || !self.fenced_files.is_empty()
            || !self.completed_tools.is_empty()
            || self.stop_failure.is_some()
            || !self.rejected_disk_debts.is_empty()
            || !self.subagent_stopped_with_debt.is_empty()
            || !self.quarantined_subagent_ids.is_empty()
            || self.quarantined_subagent_error.is_some()
            || self.subagents_spawned_this_turn > 0
            || !self.spawned_subagent_ids.is_empty()
            || self.turn_started_ms > 0
            || self.require_causal_walk_this_turn
            || self.causal_walk_empty_this_turn
            || self.research_required_before_edit
            || !self.researched.is_empty()
            || self.research_saved
            || !self.touched_repo_roots.is_empty()
            || self.amnesia_guard
            || !self.omitted_rule_ids.is_empty()
            || self.storage_error_pending.is_some()
            || !self.labile_anchors.is_empty()
            || !self.reads_without_walk_by_target.is_empty()
            || self.unwalked_reads_total > 0
            || !self.walked_targets.is_empty()
            || !self.active_file_leases.is_empty()
            || !self.in_flight_reads.is_empty()
            || self.external_fails_without_research > 0
    }
}
