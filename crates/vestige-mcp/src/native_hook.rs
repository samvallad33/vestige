//! Native hook response formatter and mission-gate helper library.
//!
//! NOTE: `vestige hook dispatch <runtime> <event>` delegates directly to the
//! canonical `vestige-hook dispatch ... --with-reflex` binary in `cli.rs` to
//! prevent split-brain drift between `vestige` and `vestige-hook`.

use std::path::{Path, PathBuf};

use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vestige_core::{GuardDecision, GuardEvalRequest, GuardEvalVerdict};
pub use vestige_hook::rules::mission::{
    MAX_MISSION_STOP_BLOCKS, MissionContract, extract_deletion_targets, verify_mission_on_stop,
};

use crate::native_gate::{
    append_receipt_with_decision, compute_action_digest, default_receipts_path,
    evaluate_gate_request, operator_home_dir, request_from_hook_stdin,
    try_consume_single_use_permit,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub enum CanonicalEvent {
    SessionStart,
    SubagentStart,
    SubagentStop,
    UserPromptSubmit,
    PreToolUse,
    PostToolUse,
    PostToolUseFailure,
    PreCompact,
    Stop,
    SessionEnd,
}

impl CanonicalEvent {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "sessionstart" | "session_start" | "session" | "agentspawn" | "taskstart" => {
                Self::SessionStart
            }
            "subagentstart" | "subagent_start" => Self::SubagentStart,
            "subagentstop" | "subagent_stop" => Self::SubagentStop,
            "userpromptsubmit"
            | "userpromptsubmitted"
            | "beforesubmitprompt"
            | "beforeagent"
            | "pre_user_prompt"
            | "preinvocation"
            | "prompt" => Self::UserPromptSubmit,
            "posttooluse" | "aftertool" | "post_run_command" | "post_write_code"
            | "post_mcp_tool_use" | "postfilesave" | "postinvocation" | "tool" => Self::PostToolUse,
            "posttoolusefailure" | "erroroccurred" => Self::PostToolUseFailure,
            "precompact" | "precompress" | "compact" => Self::PreCompact,
            "stop"
            | "agentstop"
            | "afteragent"
            | "afteragentresponse"
            | "post_cascade_response"
            | "taskcomplete"
            | "turn" => Self::Stop,
            "sessionend" | "end" => Self::SessionEnd,
            _ => Self::PreToolUse,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SessionStart => "SessionStart",
            Self::SubagentStart => "SubagentStart",
            Self::SubagentStop => "SubagentStop",
            Self::UserPromptSubmit => "UserPromptSubmit",
            Self::PreToolUse => "PreToolUse",
            Self::PostToolUse => "PostToolUse",
            Self::PostToolUseFailure => "PostToolUseFailure",
            Self::PreCompact => "PreCompact",
            Self::Stop => "Stop",
            Self::SessionEnd => "SessionEnd",
        }
    }
}

#[derive(Debug, Clone)]
pub struct HookDispatchResult {
    pub stdout_json: Value,
    pub stderr_message: Option<String>,
    pub exit_code: i32,
}

fn ok_json(stdout_json: Value) -> HookDispatchResult {
    HookDispatchResult {
        stdout_json,
        stderr_message: None,
        exit_code: 0,
    }
}

fn err_exit2(msg: String) -> HookDispatchResult {
    HookDispatchResult {
        stdout_json: json!({}),
        stderr_message: Some(msg),
        exit_code: 2,
    }
}

fn missions_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("VESTIGE_MISSIONS_DIR")
        && !dir.trim().is_empty()
    {
        return PathBuf::from(dir);
    }
    for key in ["HOME", "USERPROFILE"] {
        if let Ok(base) = std::env::var(key)
            && !base.trim().is_empty()
        {
            return PathBuf::from(base).join(".vestige").join("missions");
        }
    }
    directories::UserDirs::new()
        .map_or_else(
            || PathBuf::from(".vestige"),
            |u| u.home_dir().join(".vestige"),
        )
        .join("missions")
}

pub fn capture_mission_from_prompt(
    dir: &Path,
    session_id: &str,
    cwd: &str,
    prompt: &str,
) -> Option<MissionContract> {
    vestige_hook::rules::mission::capture_mission_from_prompt(
        dir,
        session_id,
        cwd,
        prompt,
        Utc::now().to_rfc3339(),
    )
}

pub fn format_host_response(
    runtime: &str,
    event: CanonicalEvent,
    verdict: Option<&GuardEvalVerdict>,
    additional_context: Option<&str>,
) -> HookDispatchResult {
    let rt = runtime.trim().to_ascii_lowercase();
    let is_denied = verdict.is_some_and(|v| v.decision == GuardDecision::Deny);
    let reason = verdict.map_or("", |v| v.reason.as_str());
    let rule = verdict.and_then(|v| v.rule_id.as_deref()).unwrap_or("GATE");
    let ctx = additional_context.filter(|c| !c.is_empty());

    if event == CanonicalEvent::Stop && is_denied {
        let stop_msg = format!("Vestige mission ({rule}): {reason}");
        return match rt.as_str() {
            "antigravity" | "agy" => {
                ok_json(json!({ "decision": "continue", "reason": stop_msg }))
            }
            "gemini" | "gemini-cli" => {
                ok_json(json!({ "decision": "deny", "reason": stop_msg }))
            }
            "cursor" | "roo-code" | "kilo-code" | "continue" | "zed" | "amp" => {
                ok_json(json!({ "followup_message": stop_msg }))
            }
            "copilot" => ok_json(json!({
                "permissionDecision": "deny",
                "permissionDecisionReason": stop_msg,
            })),
            "cline" => ok_json(json!({ "cancel": true, "errorMessage": stop_msg })),
            "windsurf" | "kiro" | "amazon-q" | "goose" | "crush" => err_exit2(stop_msg),
            _ => ok_json(json!({ "decision": "block", "reason": stop_msg })),
        };
    }

    let gate_msg = format!("Vestige gate ({rule}): {reason}");
    match rt.as_str() {
        "cline" => {
            if is_denied {
                ok_json(json!({ "cancel": true, "errorMessage": gate_msg }))
            } else if let Some(c) = ctx {
                ok_json(json!({ "contextModification": c }))
            } else {
                ok_json(json!({}))
            }
        }
        "copilot" => {
            if is_denied {
                ok_json(json!({
                    "permissionDecision": "deny",
                    "permissionDecisionReason": gate_msg,
                }))
            } else if let Some(c) = ctx {
                ok_json(json!({ "additionalContext": c }))
            } else {
                ok_json(json!({}))
            }
        }
        "cursor" | "roo-code" | "kilo-code" | "continue" | "zed" | "amp" => {
            if is_denied {
                ok_json(json!({
                    "permission": "deny",
                    "user_message": gate_msg,
                    "agent_message": format!("Blocked by Vestige gate ({rule}): {reason}"),
                }))
            } else if let Some(c) = ctx {
                ok_json(json!({ "additional_context": c }))
            } else {
                ok_json(json!({}))
            }
        }
        "windsurf" | "kiro" | "amazon-q" | "goose" | "crush" => {
            if is_denied {
                err_exit2(gate_msg)
            } else {
                ok_json(json!({}))
            }
        }
        "gemini" | "gemini-cli" => {
            if is_denied {
                ok_json(json!({ "decision": "deny", "reason": gate_msg }))
            } else if let Some(c) = ctx {
                ok_json(json!({
                    "hookSpecificOutput": {
                        "hookEventName": event.as_str(),
                        "additionalContext": c,
                    }
                }))
            } else {
                ok_json(json!({}))
            }
        }
        "antigravity" => {
            if is_denied {
                ok_json(json!({ "decision": "deny", "reason": gate_msg }))
            } else if let Some(c) = ctx
                && !matches!(
                    event,
                    CanonicalEvent::PreToolUse
                        | CanonicalEvent::PostToolUse
                        | CanonicalEvent::PostToolUseFailure
                )
            {
                ok_json(json!({
                    "injectSteps": [{ "systemMessage": { "systemMessage": c } }]
                }))
            } else {
                ok_json(json!({}))
            }
        }
        _ => {
            let mut spec = serde_json::Map::new();
            spec.insert("hookEventName".into(), json!(event.as_str()));
            if is_denied {
                spec.insert("permissionDecision".into(), json!("deny"));
                spec.insert("permissionDecisionReason".into(), json!(gate_msg));
            }
            if let Some(c) = ctx {
                const CLAUDE_MAX_ADDITIONAL_CONTEXT_CHARS: usize = 9_500;
                let capped = match c.char_indices().nth(CLAUDE_MAX_ADDITIONAL_CONTEXT_CHARS) {
                    Some((byte_idx, _)) => c.get(..byte_idx).unwrap_or(c),
                    None => c,
                };
                spec.insert("additionalContext".into(), json!(capped));
            }
            if spec.len() <= 1 {
                ok_json(json!({}))
            } else {
                ok_json(json!({ "hookSpecificOutput": Value::Object(spec) }))
            }
        }
    }
}

pub fn dispatch_native_hook(
    runtime: &str,
    raw_event: &str,
    raw_stdin: &str,
    write_receipt: bool,
) -> HookDispatchResult {
    let event = CanonicalEvent::parse(raw_event);
    let trimmed_stdin = raw_stdin.trim_start_matches('\u{FEFF}').trim();
    let parsed: Value = match serde_json::from_str::<Value>(trimmed_stdin) {
        Ok(v) if !trimmed_stdin.is_empty() && v.is_object() => v,
        _ => {
            let deny = GuardEvalVerdict::deny(
                "vestige-parse-gate",
                "OP-PARSE-FAIL",
                Some("ASI02".to_string()),
                "Malformed, empty, or non-object JSON stdin payload blocked fail-closed.",
                0,
            );
            return format_host_response(runtime, event, Some(&deny), None);
        }
    };
    let session_id = [
        "session_id",
        "sessionId",
        "conversationId",
        "conversation_id",
        "taskId",
        "trajectory_id",
    ]
    .into_iter()
    .find_map(|k| parsed.get(k).and_then(Value::as_str))
    .unwrap_or("");
    let cwd = parsed
        .get("cwd")
        .or_else(|| parsed.pointer("/workspacePaths/0"))
        .or_else(|| parsed.pointer("/workspace_roots/0"))
        .and_then(Value::as_str)
        .unwrap_or("");

    match event {
        CanonicalEvent::UserPromptSubmit => {
            let prompt = parsed
                .get("prompt")
                .or_else(|| parsed.get("lastUserInput"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let _mission = capture_mission_from_prompt(&missions_dir(), session_id, cwd, prompt);
            format_host_response(runtime, event, None, None)
        }
        CanonicalEvent::PreToolUse => {
            let mut req: GuardEvalRequest = request_from_hook_stdin(runtime, raw_stdin);
            req.event = event.as_str().to_string();
            let mut verdict = evaluate_gate_request(req.clone());
            let mut decision_override = None;
            if verdict.decision == GuardDecision::Deny
                && try_consume_single_use_permit(&operator_home_dir(), &compute_action_digest(&req))
            {
                verdict.decision = GuardDecision::Allow;
                verdict.reason = "Authorized by single-use owner permit.".into();
                decision_override = Some("ALLOW");
            }
            if write_receipt
                && let Err(err) = append_receipt_with_decision(
                    &default_receipts_path(),
                    &req,
                    &verdict,
                    decision_override,
                )
            {
                tracing::error!(error = %err, "vestige-hook: CRITICAL failed to persist PreToolUse receipt");
                let fail_verdict = GuardEvalVerdict::deny(
                    "vestige-receipt-gate",
                    "OP-RECEIPT-WRITE-FAILED",
                    Some("ASI09".to_string()),
                    format!("Failed to persist PreToolUse audit receipt (fail-closed): {err}"),
                    verdict.latency_us,
                );
                return format_host_response(runtime, event, Some(&fail_verdict), None);
            }
            format_host_response(runtime, event, Some(&verdict), None)
        }
        CanonicalEvent::Stop => {
            if let Some(reason) = verify_mission_on_stop(&missions_dir(), session_id) {
                let verdict = GuardEvalVerdict::deny(
                    "vestige-mission-contract",
                    "MISSION-INCOMPLETE",
                    None,
                    reason,
                    0,
                );
                return format_host_response(runtime, event, Some(&verdict), None);
            }
            format_host_response(runtime, event, None, None)
        }
        CanonicalEvent::SessionStart
        | CanonicalEvent::SubagentStart
        | CanonicalEvent::SubagentStop
        | CanonicalEvent::PostToolUse
        | CanonicalEvent::PostToolUseFailure
        | CanonicalEvent::PreCompact
        | CanonicalEvent::SessionEnd => format_host_response(runtime, event, None, None),
    }
}
