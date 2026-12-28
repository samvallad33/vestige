use super::*;

// ---------------------------------------------------------------------------
// Gate receipts
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub(super) struct GateRow {
    pub(super) kind: String,
    pub(super) digest: String,
    pub(super) prev: String,
    pub(super) rule: String,
    pub(super) rule_name: String,
    pub(super) ts: String,
    pub(super) source: String,
    pub(super) session: String,
    pub(super) cwd: String,
    pub(super) tool: String,
    pub(super) preview: String,
    pub(super) detail: String,
    pub(super) action: String,
    pub(super) call: String,
    pub(super) gate_version: String,
    pub(super) via: String,
    pub(super) stop_receipt: String,
    #[serde(default)]
    pub(super) tries: u32,
    #[serde(default)]
    pub(super) single_use: bool,
    /// Set only by `from_receipt` after the line's signature verifies. Never read back from
    /// saved state, so a row planted there grants nothing.
    #[serde(skip)]
    pub(super) grant: Option<vestige_hook::permit::ReceiptGrant>,
}

pub(super) fn clip(v: Option<&Value>, n: usize) -> String {
    let s = match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    };
    trim_chars(&s.split_whitespace().collect::<Vec<_>>().join(" "), n)
}

impl GateRow {
    pub(super) fn from_receipt(rec: &Value, permit_key: Option<&[u8; 32]>) -> Option<GateRow> {
        let kind = v_str(rec, &["decision"])?.to_string();
        let digest = v_str(rec, &["digest"])?.to_string();
        if !is_digest(&digest) {
            return None;
        }
        let mut row = GateRow {
            kind: kind.clone(),
            digest,
            prev: clip(rec.get("prev"), 64),
            rule: clip(rec.get("commitment"), 64),
            rule_name: clip(rec.get("rule"), 80),
            ts: clip(rec.get("ts"), 32),
            source: clip(rec.get("source"), 32),
            session: clip(rec.get("session"), 64),
            cwd: clip(rec.get("cwd"), 300),
            tool: clip(rec.get("tool"), 64),
            preview: clip(rec.get("action_preview"), 300),
            detail: clip(rec.get("detail").or_else(|| rec.get("why")), 300),
            action: clip(rec.get("action_digest"), 24),
            call: clip(rec.get("call"), 80),
            gate_version: clip(rec.get("gate_version"), 32),
            via: clip(rec.get("via"), 32),
            stop_receipt: clip(rec.get("stop_receipt"), 64),
            tries: 0,
            single_use: match rec.get("single_use") {
                Some(Value::Bool(v)) => *v,
                Some(Value::String(s)) => s.eq_ignore_ascii_case("true"),
                _ => false,
            },
            grant: None,
        };
        match kind.as_str() {
            "STOP" => is_rule(&row.rule).then_some(row),
            "ALLOW" => (row.via == "law_lift" || !row.action.is_empty()).then_some(row),
            "PERMIT_GRANTED" => {
                // An unsigned or forged grant line is dropped: it closes no stop and permits nothing.
                row.grant = Some(vestige_hook::permit::verify_receipt(permit_key?, rec)?);
                (is_digest(&row.stop_receipt) || !row.action.is_empty()).then_some(row)
            }
            _ => None,
        }
    }

    pub(super) fn d16(&self) -> String {
        trim_chars(&self.digest, 16)
    }
}

// ---------------------------------------------------------------------------
// State shared by every connection to one store
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(super) struct OpenStop {
    pub(super) d16: String,
    pub(super) node: String,
    pub(super) session: String,
    pub(super) rule: String,
    pub(super) action: String,
    pub(super) ts: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(super) struct Resolution {
    pub(super) node: String,
    pub(super) how: String,
    pub(super) ts: String,
    pub(super) stop_d16: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(super) struct Recent {
    pub(super) d16: String,
    pub(super) node: String,
    pub(super) rule: String,
    pub(super) ts: String,
    pub(super) preview: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(super) struct Persisted {
    #[serde(default)]
    pub(super) files: Vec<(String, u64)>,
    #[serde(default)]
    pub(super) tip: Option<String>,
    #[serde(default)]
    pub(super) started: bool,
    #[serde(default)]
    pub(super) lines_read: u64,
    #[serde(default)]
    pub(super) chain_breaks: u64,
    #[serde(default)]
    pub(super) pending: Vec<GateRow>,
    #[serde(default)]
    pub(super) done: Vec<(String, String)>,
    #[serde(default)]
    pub(super) rules: Vec<(String, String)>,
    #[serde(default)]
    pub(super) open: Vec<OpenStop>,
    #[serde(default)]
    pub(super) commands: Vec<(String, String)>,
    #[serde(default)]
    pub(super) resolutions: Vec<(String, Resolution)>,
    #[serde(default)]
    pub(super) recent: Vec<Recent>,
    #[serde(default)]
    pub(super) ledger_tip: Option<String>,
    #[serde(default)]
    pub(super) fixes: Vec<(String, pairing::Fix)>,
    #[serde(default)]
    pub(super) retired: Vec<stale::Retirement>,
    #[serde(default)]
    pub(super) retire_seq: u64,
    /// Memory only. The saved state file is not signed, so a permit is never loaded from it.
    #[serde(skip)]
    pub(super) permits: Vec<enforce::Permit>,
}

pub(in crate::tools) fn lookup<'a, T>(list: &'a [(String, T)], key: &str) -> Option<&'a T> {
    list.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
}

pub(in crate::tools) fn upsert<T>(list: &mut Vec<(String, T)>, key: &str, value: T, cap: usize) {
    list.retain(|(k, _)| k != key);
    list.push((key.to_string(), value));
    cap_vec_tail(list, cap);
}

#[derive(Clone, Debug, Default)]
pub(super) struct StopNote {
    pub(super) d16: String,
    pub(super) node: String,
    pub(super) rule: String,
    pub(super) rule_node: String,
    pub(super) preview: String,
    pub(super) detail: String,
    pub(super) ts: String,
    pub(super) resolution: Option<Resolution>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct Snapshot {
    pub(super) call: String,
    pub(super) agent: String,
    pub(super) command: Option<String>,
    pub(super) manifest: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(super) struct Held {
    pub(super) turn: u32,
    pub(super) via: String,
    pub(super) chars: usize,
    pub(super) hashes: Vec<String>,
    #[serde(default)]
    pub(super) hash: String,
    #[serde(default)]
    pub(super) seq: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(super) struct Context {
    pub(super) held: Vec<(String, Held)>,
    #[serde(default)]
    pub(super) touched: i64,
    #[serde(skip)]
    pub(super) seq_now: u64,
}

impl Context {
    pub(super) fn get(&self, id: &str) -> Option<&Held> {
        self.held.iter().find(|(k, _)| k == id).map(|(_, h)| h)
    }

    pub(super) fn hold(&mut self, id: &str, turn: u32, via: &str, body: Option<&str>) {
        let mut h = match self.held.iter().position(|(k, _)| k == id) {
            Some(pos) => {
                let mut existing = self.held.remove(pos).1;
                existing.turn = turn;
                existing.via = via.to_string();
                existing.seq = self.seq_now;
                existing
            }
            None => Held {
                turn,
                via: via.to_string(),
                seq: self.seq_now,
                ..Held::default()
            },
        };
        if let Some(body) = body {
            h.chars = h.chars.max(body.len());
            h.hash = sha256_prefix(body, 16);
            let fp = fingerprint(body);
            if !h.hashes.contains(&fp) {
                h.hashes.push(fp);
                cap_vec_tail(&mut h.hashes, HASHES_KEEP);
            }
        }
        self.held.push((id.to_string(), h));
        cap_vec_tail(&mut self.held, MANIFEST_KEEP);
    }

    pub(super) fn ids(&self) -> Vec<String> {
        self.held.iter().map(|(k, _)| k.clone()).collect()
    }

    pub(super) fn digest(&self) -> String {
        manifest_digest(&self.ids())
    }
}

pub(in crate::tools) fn manifest_digest(ids: &[String]) -> String {
    let mut sorted: Vec<&str> = ids.iter().map(String::as_str).collect();
    sorted.sort_unstable();
    sha256_prefix(&sorted.join("\n"), 16)
}

#[derive(Debug, Default)]
pub(super) struct SessionState {
    pub(super) contexts: HashMap<String, Context>,
    pub(super) snapshots: VecDeque<Snapshot>,
    pub(super) stops: Vec<StopNote>,
    pub(super) told: Vec<String>,
    pub(super) turn: u32,
    pub(super) turn_started: i64,
    pub(super) turn_chars: usize,
    pub(super) last_prompt_hash: String,
    pub(super) turn_ended: bool,
    pub(super) seen: VecDeque<(String, i64)>,
    pub(super) touched: i64,
    pub(super) last_write: Option<String>,
    pub(super) open_failures: Vec<pairing::OpenFailure>,
    pub(super) notes: Vec<String>,
    pub(super) checkpoint: Option<compaction::Checkpoint>,
    pub(super) witness_pending: Vec<witness::Pending>,
    pub(super) ledger: enforce::TurnLedger,
}

impl SessionState {
    pub(super) fn context(&mut self, agent: &str) -> &mut Context {
        let now = Utc::now().timestamp();
        if !self.contexts.contains_key(agent)
            && self.contexts.len() >= CONTEXTS_KEEP
            && let Some(oldest) = self
                .contexts
                .iter()
                .filter(|(k, _)| !k.is_empty())
                .min_by_key(|(_, c)| c.touched)
                .map(|(k, _)| k.clone())
        {
            self.contexts.remove(&oldest);
        }
        let c = self.contexts.entry(agent.to_string()).or_default();
        c.touched = now;
        c
    }

    pub(super) fn is_new_prompt_turn(&self, now: i64, prompt_hash: &str) -> bool {
        if self.turn == 0 || self.turn_ended {
            return true;
        }
        if !prompt_hash.is_empty() && !self.last_prompt_hash.is_empty() {
            return self.last_prompt_hash != prompt_hash;
        }
        now - self.turn_started > SAME_FIRING_SECS
    }

    pub(super) fn effective_turn_for_prompt(&self, now: i64, prompt_hash: &str) -> u32 {
        if self.is_new_prompt_turn(now, prompt_hash) {
            self.turn.saturating_add(1)
        } else {
            self.turn
        }
    }

    pub(super) fn start_turn_for_prompt(&mut self, now: i64, prompt_hash: &str) {
        if self.is_new_prompt_turn(now, prompt_hash) {
            self.turn = self.turn.saturating_add(1);
            self.turn_chars = 0;
            self.turn_started = now;
            self.turn_ended = false;
            if !prompt_hash.is_empty() {
                self.last_prompt_hash = prompt_hash.to_string();
            }
            self.ledger.begin_turn();
        } else if !prompt_hash.is_empty() && self.last_prompt_hash.is_empty() {
            self.last_prompt_hash = prompt_hash.to_string();
        }
    }

    pub(super) fn forget_all(&mut self) {
        self.contexts.clear();
    }

    pub(super) fn seen_before(&mut self, key: String, has_call: bool, now: i64) -> bool {
        let dup = self
            .seen
            .iter()
            .any(|(k, at)| *k == key && (has_call || now - at <= SAME_FIRING_SECS));
        if !dup {
            self.seen.push_back((key, now));
            while self.seen.len() > SEEN_KEEP {
                self.seen.pop_front();
            }
        }
        dup
    }
}
