#![no_main]

use libfuzzer_sys::fuzz_target;
use vestige_rules::automaton::normalize_for_scan;
use vestige_rules::mission::prompt_requires_net_loc_shrink;
use vestige_rules::{
    CompiledPredicate, CompiledRule, CompiledRuleSet, RULES_SCHEMA_VERSION, RuleEngine,
    RuleSurface, extract_shell_copy_payloads,
};

fn build_diff_rule_set() -> CompiledRuleSet {
    CompiledRuleSet {
        schema_version: RULES_SCHEMA_VERSION,
        revision: 1,
        updated_at_ms: 0,
        sha256: String::new(),
        rules: vec![
            CompiledRule {
                rule_id: "fuzz-cmd-rm-rf".to_string(),
                source_memory_id: "mem-fuzz-01".to_string(),
                surface: RuleSurface::ToolShell,
                summary: "Forbid recursive deletion".to_string(),
                predicate: CompiledPredicate::ForbidCommandPattern {
                    tokens: vec!["rm".to_string(), "-rf".to_string()],
                    exact_only: false,
                },
                scope: "user".to_string(),
                explicit_owner: true,
                created_at_ms: 0,
            },
            CompiledRule {
                rule_id: "fuzz-cmd-git-reset".to_string(),
                source_memory_id: "mem-fuzz-02".to_string(),
                surface: RuleSurface::ToolShell,
                summary: "Forbid hard git reset".to_string(),
                predicate: CompiledPredicate::ForbidCommandPattern {
                    tokens: vec!["git".to_string(), "reset".to_string(), "--hard".to_string()],
                    exact_only: false,
                },
                scope: "user".to_string(),
                explicit_owner: true,
                created_at_ms: 0,
            },
            CompiledRule {
                rule_id: "fuzz-cmd-exact-clean".to_string(),
                source_memory_id: "mem-fuzz-03".to_string(),
                surface: RuleSurface::ToolShell,
                summary: "Forbid exact git clean -fdx".to_string(),
                predicate: CompiledPredicate::ForbidCommandPattern {
                    tokens: vec!["git".to_string(), "clean".to_string(), "-fdx".to_string()],
                    exact_only: true,
                },
                scope: "user".to_string(),
                explicit_owner: true,
                created_at_ms: 0,
            },
            CompiledRule {
                rule_id: "fuzz-copy-forbidden".to_string(),
                source_memory_id: "mem-fuzz-04".to_string(),
                surface: RuleSurface::PublicCopy,
                summary: "Forbid leaked secret marker in outbound CLI copy".to_string(),
                predicate: CompiledPredicate::ForbidLiteral {
                    needle: "secret-internal-token".to_string(),
                    case_sensitive: false,
                    word_boundary: false,
                    code_exempt: false,
                },
                scope: "user".to_string(),
                explicit_owner: true,
                created_at_ms: 0,
            },
        ],
    }
}

fuzz_target!(|data: &[u8]| {
    let cmd_owned = String::from_utf8_lossy(data);
    let cmd = cmd_owned.as_ref();

    // 1. Normalization idempotence invariant: scanning twice must yield identical normalized output.
    let norm_lower = normalize_for_scan(cmd, true);
    let norm_lower_twice = normalize_for_scan(&norm_lower, true);
    assert_eq!(norm_lower, norm_lower_twice);

    let norm_exact = normalize_for_scan(cmd, false);
    let norm_exact_twice = normalize_for_scan(&norm_exact, false);
    assert_eq!(norm_exact, norm_exact_twice);

    // 2. Shell tokenizer & outbound copy extraction must never panic on arbitrary bytes/quotes.
    let copy_payloads = extract_shell_copy_payloads(cmd, None);

    // 3. RuleEngine shell + tool-order evaluation must be deterministic and panic-free.
    let engine = RuleEngine::new(&build_diff_rule_set());
    let v1 = engine.evaluate_tool_payload("Bash", None, None, Some(cmd), None);
    let v2 = engine.evaluate_tool_payload("Bash", None, None, Some(cmd), None);
    assert_eq!(v1.len(), v2.len());

    let _ = engine.evaluate_tool_order("Bash", Some(cmd), &[]);
    for (surface, payload) in &copy_payloads {
        let _ = engine.evaluate_text(payload, *surface);
    }

    // 4. Mission LOC-shrink heuristic must be panic-free on arbitrary text.
    let _ = prompt_requires_net_loc_shrink(cmd, false);
    let _ = prompt_requires_net_loc_shrink(cmd, true);
});
