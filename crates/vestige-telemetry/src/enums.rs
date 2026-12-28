//! Discriminant enums for telemetry frames, agent runtimes, verdicts, and passport events.

#[cfg(feature = "json")]
use serde::{Deserialize, Serialize};

/// Discriminant for `TelemetryFrame` payload variants.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "json", derive(Serialize, Deserialize))]
pub enum EventKind {
    Unknown = 0,
    RsbHydration = 1,
    OperatorPreToolUse = 2,
    OperatorPostToolUse = 3,
    StrataCommit = 4,
    PassportLifecycle = 5,
    EventsDropped = 6,
    Heartbeat = 7,
}

impl EventKind {
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::RsbHydration,
            2 => Self::OperatorPreToolUse,
            3 => Self::OperatorPostToolUse,
            4 => Self::StrataCommit,
            5 => Self::PassportLifecycle,
            6 => Self::EventsDropped,
            7 => Self::Heartbeat,
            _ => Self::Unknown,
        }
    }
}

/// Runtime identifier across all 24 supported coding-agent hosts.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "json", derive(Serialize, Deserialize))]
pub enum RuntimeKind {
    Unknown = 0,
    ClaudeCode = 1,
    Codex = 2,
    Antigravity = 3,
    Cursor = 4,
    Windsurf = 5,
    GeminiCli = 6,
    Cline = 7,
    Copilot = 8,
    RooCode = 9,
    KiloCode = 10,
    Continue = 11,
    Zed = 12,
    Amp = 13,
    Kiro = 14,
    AmazonQ = 15,
    Goose = 16,
    Crush = 17,
    Aider = 18,
    OpenCode = 19,
    Junie = 20,
    Trae = 21,
    Devin = 22,
    Droid = 23,
    McpClient = 24,
}

impl RuntimeKind {
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::ClaudeCode,
            2 => Self::Codex,
            3 => Self::Antigravity,
            4 => Self::Cursor,
            5 => Self::Windsurf,
            6 => Self::GeminiCli,
            7 => Self::Cline,
            8 => Self::Copilot,
            9 => Self::RooCode,
            10 => Self::KiloCode,
            11 => Self::Continue,
            12 => Self::Zed,
            13 => Self::Amp,
            14 => Self::Kiro,
            15 => Self::AmazonQ,
            16 => Self::Goose,
            17 => Self::Crush,
            18 => Self::Aider,
            19 => Self::OpenCode,
            20 => Self::Junie,
            21 => Self::Trae,
            22 => Self::Devin,
            23 => Self::Droid,
            24 => Self::McpClient,
            _ => Self::Unknown,
        }
    }

    #[must_use]
    pub fn from_label(label: &str) -> Self {
        let lower = label.trim().to_ascii_lowercase();
        if lower.is_empty() {
            return Self::Unknown;
        }
        if lower.contains("claude") {
            Self::ClaudeCode
        } else if lower.contains("codex") {
            Self::Codex
        } else if lower.contains("antigravity") || lower == "agy" {
            Self::Antigravity
        } else if lower.contains("cursor") {
            Self::Cursor
        } else if lower.contains("windsurf") || lower.contains("codeium") {
            Self::Windsurf
        } else if lower.contains("gemini") {
            Self::GeminiCli
        } else if lower.contains("cline") {
            Self::Cline
        } else if lower.contains("copilot") {
            Self::Copilot
        } else if lower.contains("roo") {
            Self::RooCode
        } else if lower.contains("kilo") {
            Self::KiloCode
        } else if lower.contains("continue") {
            Self::Continue
        } else if lower.contains("zed") {
            Self::Zed
        } else if lower == "amp" || lower.contains("ampcode") {
            Self::Amp
        } else if lower.contains("kiro") {
            Self::Kiro
        } else if lower.contains("amazon") || lower == "q" || lower.contains("q-cli") {
            Self::AmazonQ
        } else if lower.contains("goose") {
            Self::Goose
        } else if lower.contains("crush") {
            Self::Crush
        } else if lower.contains("aider") {
            Self::Aider
        } else if lower.contains("opencode") {
            Self::OpenCode
        } else if lower.contains("junie") {
            Self::Junie
        } else if lower.contains("trae") {
            Self::Trae
        } else if lower.contains("devin") {
            Self::Devin
        } else if lower.contains("droid") || lower.contains("factory") {
            Self::Droid
        } else if lower.contains("mcp") {
            Self::McpClient
        } else {
            Self::Unknown
        }
    }

    #[inline]
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Unknown => "Unknown",
            Self::ClaudeCode => "Claude Code",
            Self::Codex => "Codex",
            Self::Antigravity => "Antigravity",
            Self::Cursor => "Cursor",
            Self::Windsurf => "Windsurf",
            Self::GeminiCli => "Gemini CLI",
            Self::Cline => "Cline",
            Self::Copilot => "GitHub Copilot",
            Self::RooCode => "Roo Code",
            Self::KiloCode => "Kilo Code",
            Self::Continue => "Continue",
            Self::Zed => "Zed",
            Self::Amp => "Amp",
            Self::Kiro => "Kiro",
            Self::AmazonQ => "Amazon Q",
            Self::Goose => "Goose",
            Self::Crush => "Crush",
            Self::Aider => "Aider",
            Self::OpenCode => "OpenCode",
            Self::Junie => "Junie",
            Self::Trae => "Trae",
            Self::Devin => "Devin",
            Self::Droid => "Factory Droid",
            Self::McpClient => "MCP Client",
        }
    }
}

/// Gate verdict constants (`PASS = 0`, `WARN = 1`, `BLOCK = 2`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "json", derive(Serialize, Deserialize))]
pub enum GateVerdict {
    Pass = 0,
    Warn = 1,
    Block = 2,
}

/// Block reason constants.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "json", derive(Serialize, Deserialize))]
pub enum BlockReason {
    None = 0,
    VestigeRules = 1,
    LophatBeta1Loop = 2,
    InfotheoryDeltaKSpike = 3,
}

/// Subagent Passport lifecycle event kind.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "json", derive(Serialize, Deserialize))]
pub enum PassportEventKind {
    Fork = 0,
    Join = 1,
    Quarantine = 2,
}
