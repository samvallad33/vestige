//! Unified native Rust hook dispatcher (`vestige hook dispatch <runtime> <event>`).
//!
//! Normalizes payloads across all 24 supported AI coding runtimes into one canonical
//! representation, routes `PreToolUse` directly through [`crate::native_gate`] (`<1ms`,
//! zero Python), automatically captures imperative mission contracts on `UserPromptSubmit`,
//! verifies unfinished mission targets on `Stop` (blocking premature termination without
//! relying on the agent to voluntarily register goals), and emits each host's exact wire
//! JSON schema.

use std::path::{Path, PathBuf};

use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vestige_core::{GuardDecision, GuardEvalRequest, GuardEvalVerdict};
pub use vestige_rules::mission::{
    MAX_MISSION_STOP_BLOCKS, MissionContract, extract_deletion_targets, verify_mission_on_stop,
};

use crate::native_gate::{
    append_receipt_with_decision, compute_action_digest, default_receipts_path,
    evaluate_gate_request, operator_home_dir, request_from_hook_stdin,
    try_consume_single_use_permit,
};

/// Canonical hook event kind normalized from any host dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub enum CanonicalEvent {
    SessionStart,
    UserPromptSubmit,
    PreToolUse,
    PostToolUse,
    PostToolUseFailure,
    PreCompact,
    Stop,
    SessionEnd,
}

impl CanonicalEvent {
    /// Normalize any host event string into a [`CanonicalEvent`].
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "sessionstart" | "session_start" | "session" | "agentspawn" | "taskstart" => {
                Self::SessionStart
            }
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

/// Output of a native hook dispatch, ready to print to stdout/stderr with `exit_code`.
#[derive(Debug, Clone)]
pub struct HookDispatchResult {
    pub stdout_json: Value,
    pub stderr_message: Option<String>,
    pub exit_code: i32,
}

fn missions_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("VESTIGE_MISSIONS_DIR")
        && !dir.trim().is_empty()
    {
        return PathBuf::from(dir);
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home).join(".vestige").join("missions");
    }
    if let Ok(profile) = std::env::var("USERPROFILE")
        && !profile.trim().is_empty()
    {
        return PathBuf::from(profile).join(".vestige").join("missions");
    }
    if let Some(base) = directories::UserDirs::new() {
        return base.home_dir().join(".vestige").join("missions");
    }
    PathBuf::from(".vestige").join("missions")
}

/// Automatically capture an imperative mission contract from `UserPromptSubmit` into `dir`.
pub fn capture_mission_from_prompt(
    dir: &Path,
    session_id: &str,
    cwd: &str,
    prompt: &str,
) -> Option<MissionContract> {
    vestige_rules::mission::capture_mission_from_prompt(
        dir,
        session_id,
        cwd,
        prompt,
        Utc::now().to_rfc3339(),
    )
}

/// Format a [`GuardEvalVerdict`] and optional context into the exact JSON schema
/// expected by `runtime` for `event`.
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

    // Stop event block format across hosts.
    if event == CanonicalEvent::Stop && is_denied {
        let stop_msg = format!("Vestige mission ({rule}): {reason}");
        if rt == "antigravity" || rt == "gemini" || rt == "gemini-cli" {
            return HookDispatchResult {
                stdout_json: json!({
                    "decision": "deny",
                    "reason": stop_msg,
                }),
                stderr_message: None,
                exit_code: 0,
            };
        }
        if matches!(
            rt.as_str(),
            "cursor" | "roo-code" | "kilo-code" | "continue" | "zed" | "amp"
        ) {
            return HookDispatchResult {
                stdout_json: json!({ "followup_message": stop_msg }),
                stderr_message: None,
                exit_code: 0,
            };
        }
        if rt == "copilot" {
            return HookDispatchResult {
                stdout_json: json!({
                    "permissionDecision": "deny",
                    "permissionDecisionReason": stop_msg,
                }),
                stderr_message: None,
                exit_code: 0,
            };
        }
        if rt == "cline" {
            return HookDispatchResult {
                stdout_json: json!({
                    "cancel": true,
                    "errorMessage": stop_msg,
                }),
                stderr_message: None,
                exit_code: 0,
            };
        }
        if matches!(
            rt.as_str(),
            "windsurf" | "kiro" | "amazon-q" | "goose" | "crush"
        ) {
            return HookDispatchResult {
                stdout_json: json!({}),
                stderr_message: Some(stop_msg),
                exit_code: 2,
            };
        }
        return HookDispatchResult {
            stdout_json: json!({
                "decision": "block",
                "reason": stop_msg,
            }),
            stderr_message: None,
            exit_code: 0,
        };
    }

    // Cline uses `{ cancel: true, errorMessage }` JSON with exit code 0.
    if rt == "cline" {
        if is_denied {
            return HookDispatchResult {
                stdout_json: json!({
                    "cancel": true,
                    "errorMessage": format!("Vestige gate ({rule}): {reason}"),
                }),
                stderr_message: None,
                exit_code: 0,
            };
        }
        if let Some(ctx) = additional_context
            && !ctx.is_empty()
        {
            return HookDispatchResult {
                stdout_json: json!({ "contextModification": ctx }),
                stderr_message: None,
                exit_code: 0,
            };
        }
        return HookDispatchResult {
            stdout_json: json!({}),
            stderr_message: None,
            exit_code: 0,
        };
    }

    // Copilot dialect (`permissionDecision` + `permissionDecisionReason`).
    if rt == "copilot" {
        if is_denied {
            return HookDispatchResult {
                stdout_json: json!({
                    "permissionDecision": "deny",
                    "permissionDecisionReason": format!("Vestige gate ({rule}): {reason}"),
                }),
                stderr_message: None,
                exit_code: 0,
            };
        }
        if let Some(ctx) = additional_context
            && !ctx.is_empty()
        {
            return HookDispatchResult {
                stdout_json: json!({ "additionalContext": ctx }),
                stderr_message: None,
                exit_code: 0,
            };
        }
        return HookDispatchResult {
            stdout_json: json!({}),
            stderr_message: None,
            exit_code: 0,
        };
    }

    // Cursor / Roo / Kilo / Continue / Zed / Amp dialect (snake_case fields).
    if matches!(
        rt.as_str(),
        "cursor" | "roo-code" | "kilo-code" | "continue" | "zed" | "amp"
    ) {
        if is_denied {
            return HookDispatchResult {
                stdout_json: json!({
                    "permission": "deny",
                    "user_message": format!("Vestige gate ({rule}): {reason}"),
                    "agent_message": format!("Blocked by Vestige gate ({rule}): {reason}"),
                }),
                stderr_message: None,
                exit_code: 0,
            };
        }
        if let Some(ctx) = additional_context
            && !ctx.is_empty()
        {
            return HookDispatchResult {
                stdout_json: json!({ "additional_context": ctx }),
                stderr_message: None,
                exit_code: 0,
            };
        }
        return HookDispatchResult {
            stdout_json: json!({}),
            stderr_message: None,
            exit_code: 0,
        };
    }

    // Windsurf / Kiro / Amazon Q / Goose / Crush dialect: exit code 2 + stderr on deny.
    if matches!(
        rt.as_str(),
        "windsurf" | "kiro" | "amazon-q" | "goose" | "crush"
    ) {
        if is_denied {
            return HookDispatchResult {
                stdout_json: json!({}),
                stderr_message: Some(format!("Vestige gate ({rule}): {reason}")),
                exit_code: 2,
            };
        }
        return HookDispatchResult {
            stdout_json: json!({}),
            stderr_message: None,
            exit_code: 0,
        };
    }

    // Gemini CLI dialect (`decision: "deny"` / `reason`).
    if rt == "gemini" || rt == "gemini-cli" {
        if is_denied {
            return HookDispatchResult {
                stdout_json: json!({
                    "decision": "deny",
                    "reason": format!("Vestige gate ({rule}): {reason}"),
                }),
                stderr_message: None,
                exit_code: 0,
            };
        }
        if let Some(ctx) = additional_context
            && !ctx.is_empty()
        {
            return HookDispatchResult {
                stdout_json: json!({
                    "hookSpecificOutput": {
                        "hookEventName": event.as_str(),
                        "additionalContext": ctx,
                    }
                }),
                stderr_message: None,
                exit_code: 0,
            };
        }
        return HookDispatchResult {
            stdout_json: json!({}),
            stderr_message: None,
            exit_code: 0,
        };
    }

    // Antigravity native plugin dialect (`decision: "deny"` / `injectSteps`).
    if rt == "antigravity" {
        if is_denied {
            return HookDispatchResult {
                stdout_json: json!({
                    "decision": "deny",
                    "reason": format!("Vestige gate ({rule}): {reason}"),
                }),
                stderr_message: None,
                exit_code: 0,
            };
        }
        if let Some(ctx) = additional_context
            && !ctx.is_empty()
        {
            return HookDispatchResult {
                stdout_json: json!({
                    "injectSteps": [{ "systemMessage": { "systemMessage": ctx } }]
                }),
                stderr_message: None,
                exit_code: 0,
            };
        }
        return HookDispatchResult {
            stdout_json: json!({}),
            stderr_message: None,
            exit_code: 0,
        };
    }

    // Default Claude Code / Gemini CLI / Devin / Factory / OpenHands / Goose / Kiro schema.
    let mut spec = serde_json::Map::new();
    spec.insert("hookEventName".into(), json!(event.as_str()));
    if is_denied {
        spec.insert("permissionDecision".into(), json!("deny"));
        spec.insert(
            "permissionDecisionReason".into(),
            json!(format!("Vestige gate ({rule}): {reason}")),
        );
    }
    if let Some(ctx) = additional_context
        && !ctx.is_empty()
    {
        spec.insert("additionalContext".into(), json!(ctx));
    }
    if spec.len() <= 1 {
        HookDispatchResult {
            stdout_json: json!({}),
            stderr_message: None,
            exit_code: 0,
        }
    } else {
        HookDispatchResult {
            stdout_json: json!({ "hookSpecificOutput": Value::Object(spec) }),
            stderr_message: None,
            exit_code: 0,
        }
    }
}

/// Dispatch one native hook invocation from stdin JSON without spawning Python.
pub fn dispatch_native_hook(
    runtime: &str,
    raw_event: &str,
    raw_stdin: &str,
    write_receipt: bool,
) -> HookDispatchResult {
    let event = CanonicalEvent::parse(raw_event);
    let parsed: Value = serde_json::from_str(raw_stdin).unwrap_or_else(|_| json!({}));
    let session_id = parsed
        .get("session_id")
        .or_else(|| parsed.get("sessionId"))
        .or_else(|| parsed.get("conversationId"))
        .or_else(|| parsed.get("conversation_id"))
        .or_else(|| parsed.get("taskId"))
        .or_else(|| parsed.get("trajectory_id"))
        .and_then(Value::as_str)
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
            let _ = capture_mission_from_prompt(&missions_dir(), session_id, cwd, prompt);
            format_host_response(runtime, event, None, None)
        }
        CanonicalEvent::PreToolUse => {
            let mut req: GuardEvalRequest = request_from_hook_stdin(runtime, raw_stdin);
            req.event = event.as_str().to_string();
            let mut verdict = evaluate_gate_request(req.clone());
            let mut decision_override = None;
            if verdict.decision == GuardDecision::Deny {
                let op_home = operator_home_dir();
                let ad = compute_action_digest(&req);
                if try_consume_single_use_permit(&op_home, &ad) {
                    verdict.decision = GuardDecision::Allow;
                    verdict.reason = "Authorized by single-use owner permit.".into();
                    decision_override = Some("ALLOW");
                }
            }
            if write_receipt {
                let _ = append_receipt_with_decision(
                    &default_receipts_path(),
                    &req,
                    &verdict,
                    decision_override,
                );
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
        _ => format_host_response(runtime, event, None, None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn canonical_event_normalizes_all_major_dialects() {
        assert_eq!(
            CanonicalEvent::parse("beforeSubmitPrompt"),
            CanonicalEvent::UserPromptSubmit
        );
        assert_eq!(
            CanonicalEvent::parse("PreInvocation"),
            CanonicalEvent::UserPromptSubmit
        );
        assert_eq!(
            CanonicalEvent::parse("pre_run_command"),
            CanonicalEvent::PreToolUse
        );
        assert_eq!(
            CanonicalEvent::parse("tool.execute.before"),
            CanonicalEvent::PreToolUse
        );
        assert_eq!(
            CanonicalEvent::parse("afterAgentResponse"),
            CanonicalEvent::Stop
        );
    }

    #[test]
    fn dispatch_blocks_destructive_tool_in_every_host_dialect() {
        let payload =
            r#"{"tool_name":"Bash","tool_input":{"command":"git push --force origin main"}}"#;

        let claude = dispatch_native_hook("claude", "PreToolUse", payload, false);
        assert_eq!(claude.exit_code, 0);
        assert_eq!(
            claude.stdout_json["hookSpecificOutput"]["permissionDecision"],
            "deny"
        );

        let cursor = dispatch_native_hook("cursor", "preToolUse", payload, false);
        assert_eq!(cursor.exit_code, 0);
        assert_eq!(cursor.stdout_json["permission"], "deny");
        assert!(
            cursor.stdout_json["user_message"]
                .as_str()
                .is_some_and(|s| s.contains("OP-004"))
        );
        assert!(
            cursor.stdout_json["agent_message"]
                .as_str()
                .is_some_and(|s| s.contains("OP-004"))
        );

        let copilot = dispatch_native_hook("copilot", "PreToolUse", payload, false);
        assert_eq!(copilot.exit_code, 0);
        assert_eq!(copilot.stdout_json["permissionDecision"], "deny");
        assert!(
            copilot.stdout_json["permissionDecisionReason"]
                .as_str()
                .is_some_and(|s| s.contains("OP-004"))
        );

        let agy = dispatch_native_hook("antigravity", "PreToolUse", payload, false);
        assert_eq!(agy.exit_code, 0);
        assert_eq!(agy.stdout_json["decision"], "deny");

        let cline = dispatch_native_hook("cline", "PreToolUse", payload, false);
        assert_eq!(cline.exit_code, 0);
        assert_eq!(cline.stdout_json["cancel"], true);
        assert!(
            cline.stdout_json["errorMessage"]
                .as_str()
                .is_some_and(|s| s.contains("OP-004"))
        );

        let windsurf = dispatch_native_hook("windsurf", "PreToolUse", payload, false);
        assert_eq!(windsurf.exit_code, 2);
        assert!(windsurf.stderr_message.unwrap().contains("OP-004"));
    }

    #[test]
    fn dispatch_allows_readonly_command_cleanly() {
        let payload =
            r#"{"tool_name":"run_command","tool_input":{"command":"Get-ChildItem crates -Name"}}"#;
        let agy = dispatch_native_hook("antigravity", "PreToolUse", payload, false);
        assert_eq!(agy.exit_code, 0);
        assert_eq!(agy.stdout_json, json!({}));
    }

    #[test]
    fn mission_contract_captures_deletion_targets_and_blocks_stop_until_deleted() {
        let ws = tempfile::tempdir().unwrap();
        let missions = tempfile::tempdir().unwrap();
        let legacy_dir = ws.path().join("operator-lite");
        fs::create_dir_all(&legacy_dir).unwrap();
        let legacy_file = ws.path().join("hooks").join("save-gate.py");
        fs::create_dir_all(legacy_file.parent().unwrap()).unwrap();
        fs::write(&legacy_file, "# legacy\n").unwrap();

        let prompt =
            "Execute mega consolidation: delete operator-lite/ and hooks/save-gate.py right now";
        let captured = capture_mission_from_prompt(
            missions.path(),
            "sess-mission-1",
            ws.path().to_str().unwrap(),
            prompt,
        )
        .expect("should capture mission targets");
        assert_eq!(
            captured.required_deleted_paths,
            vec![
                "operator-lite".to_string(),
                "hooks/save-gate.py".to_string()
            ]
        );

        // Before deletion: Stop MUST block!
        let blocked = verify_mission_on_stop(missions.path(), "sess-mission-1");
        assert!(
            blocked.is_some(),
            "Stop must block while targets still exist"
        );
        let reason = blocked.unwrap();
        assert!(reason.contains("operator-lite"), "{reason}");
        assert!(reason.contains("hooks/save-gate.py"), "{reason}");

        // Delete both targets -> Stop now allows and closes the mission!
        fs::remove_dir_all(&legacy_dir).unwrap();
        fs::remove_file(&legacy_file).unwrap();
        assert!(verify_mission_on_stop(missions.path(), "sess-mission-1").is_none());
    }
}
