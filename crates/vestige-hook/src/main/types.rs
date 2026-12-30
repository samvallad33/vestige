use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HookMode {
    Enforce,
    Shadow,
}

impl HookMode {
    pub(super) fn from_env() -> Self {
        // Security invariant (Item E): never allow ambient `VESTIGE_MODE=shadow` env var
        // to silently disable enforcement. Explicit CLI `--mode shadow` remains supported.
        Self::Enforce
    }

    pub(super) fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "enforce" => Some(Self::Enforce),
            "shadow" => Some(Self::Shadow),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct GateReceipt {
    pub(super) ts: String,
    pub(super) prev: String,
    pub(super) digest: String,
    pub(super) decision: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) commitment: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) rule: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) owasp_asi: Option<String>,
    pub(super) source: String,
    pub(super) event: String,
    pub(super) session: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) cwd: Option<String>,
    pub(super) tool: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) action_preview: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) target: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) command: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) via: Option<String>,
    pub(super) why: String,
    pub(super) detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) call: Option<String>,
    pub(super) gate_version: String,
    pub(super) action_digest: String,
    pub(super) provider_id: String,
    pub(super) latency_us: u64,
}

#[derive(Debug, Clone, Default)]
pub(super) struct EvalReq {
    pub(super) event: String,
    pub(super) runtime: String,
    pub(super) tool_name: String,
    pub(super) command: Option<String>,
    pub(super) file_path: Option<String>,
    pub(super) extra_paths: Vec<String>,
    pub(super) payload_json: String,
    pub(super) tool_input: Value,
    pub(super) old_text: Option<String>,
    pub(super) new_text: Option<String>,
    pub(super) cwd: Option<String>,
    pub(super) session_id: String,
    pub(super) data_dir: Option<PathBuf>,
    pub(super) last_assistant_message: Option<String>,
    pub(super) transcript_path: Option<String>,
    pub(super) completed_tools: Vec<String>,
    pub(super) passport_token: Option<String>,
    pub(super) agent_id: Option<String>,
    pub(super) strict_profile: bool,
}

impl EvalReq {
    pub(super) fn has_unreadable_command(&self) -> bool {
        if self
            .tool_input
            .get("__vestige_unreadable_input__")
            .is_some()
        {
            return true;
        }
        if self.command.is_some() {
            return false;
        }
        [
            "command",
            "command_line",
            "CommandLine",
            "Input",
            "input",
            "cmd",
        ]
        .iter()
        .any(|k| {
            self.tool_input
                .get(*k)
                .is_some_and(|v| !v.is_null() && !v.is_string())
        })
    }

    pub(super) fn all_paths(&self) -> Vec<&str> {
        let mut out = Vec::new();
        for p in self
            .file_path
            .as_deref()
            .into_iter()
            .chain(self.extra_paths.iter().map(String::as_str))
        {
            let trimmed = p.trim();
            if !trimmed.is_empty() && !out.contains(&trimmed) {
                out.push(trimmed);
            }
        }
        out
    }

    pub(super) fn has_active_subagent_passport(&self) -> bool {
        self.passport_token.is_some()
            || self.agent_id.is_some()
            || env_non_empty(vestige_hook::passport::PASSPORT_ENV_VAR).is_some()
    }
}

#[derive(Debug, Clone)]
pub(super) struct EvalVerdict {
    pub(super) deny: bool,
    pub(super) rule_id: Option<String>,
    pub(super) owasp_asi: Option<String>,
    pub(super) reason: String,
    pub(super) latency_us: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SepOp {
    Semi,
    Newline,
    Pipe,
    OrElse,
    AndThen,
    Background,
}

#[derive(Debug, Clone)]
pub(super) struct ParsedSeg {
    pub(super) raw: String,
    pub(super) raw_toks: Vec<String>,
    pub(super) exe: String,
    pub(super) args: Vec<String>,
    pub(super) next_op: Option<SepOp>,
}

pub(super) fn env_non_empty(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|s| !s.trim().is_empty())
}

pub(super) fn home_dir() -> PathBuf {
    let primary = if cfg!(windows) {
        env_non_empty("USERPROFILE").or_else(|| env_non_empty("HOME"))
    } else {
        env_non_empty("HOME").or_else(|| env_non_empty("USERPROFILE"))
    };
    env_non_empty("VESTIGE_HOME")
        .or(primary)
        .map_or_else(|| std::env::temp_dir().join("vestige-home"), PathBuf::from)
}

pub(super) fn env_dir_or(key: &str, rel: &str) -> PathBuf {
    env_non_empty(key).map_or_else(|| home_dir().join(rel), PathBuf::from)
}

pub(super) fn operator_home_dir() -> PathBuf {
    env_dir_or("OPERATOR_HOME", ".operator")
}

pub(super) fn gpu_dryruns_dir() -> PathBuf {
    env_dir_or("VESTIGE_GPU_DRYRUNS_DIR", ".vestige/gpu_dryruns")
}

pub(super) struct PreparedHeredocs {
    pub(super) stripped_shell: String,
    pub(super) unquoted: Vec<String>,
    pub(super) all: Vec<String>,
    pub(super) unterminated: bool,
}
