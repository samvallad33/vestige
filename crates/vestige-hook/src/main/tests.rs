//! Broken rule stores and a broken store registry, seen from the gate.

use std::error::Error;

use vestige_hook::rules::{
    CompiledPredicate, CompiledRule, CompiledRuleSet, RuleSurface, rules_snapshot_path,
    save_snapshot_atomic,
};

use super::stop_rules::check_stop_compiled_rules_in;
use super::*;

fn gate_req(tool: &str, file: &Path, data_dir: &Path) -> EvalReq {
    EvalReq {
        event: "PreToolUse".to_string(),
        runtime: "claude".to_string(),
        tool_name: tool.to_string(),
        command: None,
        file_path: Some(file.to_string_lossy().into_owned()),
        extra_paths: Vec::new(),
        payload_json: String::new(),
        tool_input: Value::Null,
        old_text: None,
        new_text: Some("hello".to_string()),
        cwd: None,
        session_id: "registry-gate".to_string(),
        data_dir: Some(data_dir.to_path_buf()),
        last_assistant_message: None,
        transcript_path: None,
        completed_tools: Vec::new(),
        passport_token: None,
        agent_id: None,
    }
}

#[test]
fn a_corrupt_store_registry_denies_writes_and_stops_but_not_reads() -> Result<(), Box<dyn Error>> {
    let home = tempfile::tempdir()?;
    let data = tempfile::tempdir()?;
    let work = tempfile::tempdir()?;
    let file = work.path().join("notes.txt");
    let write = gate_req("Write", &file, data.path());
    let read = gate_req("Read", &file, data.path());

    let without_registry = evaluate_gate_with_home(&write, home.path());
    assert!(!without_registry.deny, "{}", without_registry.reason);

    fs::create_dir_all(home.path().join(".vestige"))?;
    fs::write(home.path().join(".vestige/stores.json"), "{not json")?;

    let denied = evaluate_gate_with_home(&write, home.path());
    assert!(denied.deny, "a write passed with an unreadable registry");
    assert_eq!(denied.rule_id.as_deref(), Some("OP-RULES-CORRUPT"));

    let allowed = evaluate_gate_with_home(&read, home.path());
    assert!(!allowed.deny, "{}", allowed.reason);

    let extra = resolve_extra_rule_dirs_from(data.path(), home.path());
    let stop = check_stop_compiled_rules_in(data.path(), "registry-gate", "All done.", extra);
    assert_eq!(
        stop.and_then(|(_, verdict)| verdict.rule_id).as_deref(),
        Some("OP-RULES-CORRUPT")
    );
    Ok(())
}

fn save_rule_forbidding(dir: &Path, tool: &str) -> Result<(), String> {
    let mut set = CompiledRuleSet {
        rules: vec![CompiledRule {
            rule_id: format!("no-{tool}"),
            source_memory_id: format!("mem-no-{tool}"),
            surface: RuleSurface::ToolOrder,
            summary: format!("never use {tool}"),
            predicate: CompiledPredicate::ForbidToolUse {
                tool_names: vec![tool.to_string()],
                shell_verbs: Vec::new(),
            },
            scope: "user".to_string(),
            explicit_owner: true,
            created_at_ms: 0,
        }],
        ..CompiledRuleSet::default()
    };
    save_snapshot_atomic(dir, &mut set)
}

#[test]
fn a_lost_primary_snapshot_keeps_the_other_stores_rules_on_reads() -> Result<(), Box<dyn Error>> {
    let home = tempfile::tempdir()?;
    let data = tempfile::tempdir()?;
    let other = tempfile::tempdir()?;
    let file = tempfile::tempdir()?;
    let file = file.path().join("notes.txt");
    save_rule_forbidding(data.path(), "Write")?;
    save_rule_forbidding(other.path(), "Read")?;
    fs::create_dir_all(home.path().join(".vestige"))?;
    fs::write(
        home.path().join(".vestige/stores.json"),
        json!({"stores": [{"path": other.path()}]}).to_string(),
    )?;
    fs::remove_file(rules_snapshot_path(data.path()))?;

    let write = evaluate_gate_with_home(&gate_req("Write", &file, data.path()), home.path());
    assert_eq!(write.rule_id.as_deref(), Some("OP-RULES-CORRUPT"));

    let read = evaluate_gate_with_home(&gate_req("Read", &file, data.path()), home.path());
    assert!(
        read.deny,
        "the other store's rule stopped applying to reads"
    );
    assert_eq!(read.rule_id.as_deref(), Some("MEM-RULE"));
    Ok(())
}
