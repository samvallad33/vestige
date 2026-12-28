use std::error::Error;
use std::fs;

use super::*;
use crate::rules::{CompiledPredicate, RuleSurface};

/// A store holding one rule, saved the way the engine saves it.
fn store_with_a_rule() -> Result<tempfile::TempDir, Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let mut set = CompiledRuleSet {
        rules: vec![CompiledRule {
            rule_id: "r1".to_string(),
            source_memory_id: "mem-1".to_string(),
            surface: RuleSurface::ToolShell,
            summary: "never write to secrets".to_string(),
            predicate: CompiledPredicate::ForbidPathPrefix {
                path_fragment: "secrets/".to_string(),
            },
            scope: "user".to_string(),
            explicit_owner: true,
            created_at_ms: 0,
        }],
        ..CompiledRuleSet::default()
    };
    save_snapshot_atomic(dir.path(), &mut set)?;
    Ok(dir)
}

#[test]
fn a_lost_snapshot_beside_its_last_good_copy_is_corrupt() -> Result<(), Box<dyn Error>> {
    let dir = store_with_a_rule()?;
    fs::remove_file(rules_snapshot_path(dir.path()))?;
    let loaded = try_load_snapshot(dir.path());
    assert!(
        matches!(loaded, Err(RuleStoreError::IoError(_))),
        "{loaded:?}"
    );
    assert!(has_rules_state(dir.path()));
    let merged = try_load_merged_snapshot(dir.path(), &[]);
    assert!(merged.is_err(), "{merged:?}");

    let untouched = tempfile::tempdir()?;
    assert!(try_load_snapshot(untouched.path())?.is_none());
    assert!(!has_rules_state(untouched.path()));
    Ok(())
}

#[test]
fn a_last_good_copy_without_its_signature_is_not_served() -> Result<(), Box<dyn Error>> {
    let dir = store_with_a_rule()?;
    let signed = try_load_last_good_snapshot(dir.path())?;
    assert_eq!(signed.map(|s| s.rules.len()), Some(1));

    fs::write(rules_backup_sig_path(dir.path()), "")?;
    let emptied = try_load_last_good_snapshot(dir.path());
    assert!(emptied.is_err(), "{emptied:?}");

    fs::remove_file(rules_backup_sig_path(dir.path()))?;
    let removed = try_load_last_good_snapshot(dir.path());
    assert!(removed.is_err(), "{removed:?}");
    Ok(())
}
