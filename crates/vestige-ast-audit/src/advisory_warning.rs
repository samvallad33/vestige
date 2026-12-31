//! **AST-005**: Ban runtime advisory warnings & soft-fail escape hatches in
//! security/enforcement crates (`vestige-hook`, `reflex`, `native_gate`,
//! `seed_provider`, and `cognitive_kernel`).
//!
//! Zero `// SILENT-OK:` bypasses and zero allowlist entries are honored for this rule.

use crate::lexer::{TokenKind, lex_rust};
use crate::{AstRule, Finding};

// Split via concat! so this auditor never flags its own source.
const BANNED_SUBSTRINGS: &[(&str, &str)] = &[
    (
        concat!("vestige ", "warning"),
        "advisory runtime warning string",
    ),
    (
        concat!("vestige ", "advisory"),
        "advisory runtime warning string",
    ),
    (
        concat!("vestige-stop-", "advisory"),
        "advisory stop warning string",
    ),
    (
        concat!("vestige-stop-security-", "advisory"),
        "advisory stop security warning string",
    ),
    (
        concat!("demoted_", "ctx"),
        "demoted advisory context injection",
    ),
    (concat!("daemon check ", "skipped"), "skipped daemon gate"),
    (
        concat!("spool replay ", "deferred"),
        "deferred spool replay",
    ),
    (concat!("warn", "-only"), "warn-only enforcement path"),
    (
        concat!("advisory", "-only"),
        "advisory-only enforcement path",
    ),
    (
        concat!("shadow", "_stop"),
        "SHADOW_STOP non-blocking verdict",
    ),
    (
        concat!("VESTIGE_ALLOW_TIMEOUT_", "FAIL_OPEN"),
        "timeout fail-open env escape",
    ),
    (
        concat!("VESTIGE_RELAX_", "FAIL_CLOSED"),
        "relax fail-closed env escape",
    ),
    (
        concat!("VESTIGE_RELAX_", "NOISY_RULES"),
        "mute noisy rules env escape",
    ),
    (
        concat!("pending_context_omit_", "warning"),
        "non-blocking omit warning field",
    ),
];

const ENFORCED_PREFIXES: &[&str] = &[
    "crates/vestige-hook/src/",
    "crates/vestige-mcp/src/tools/reflex/",
    "crates/vestige-mcp/src/native_gate/",
    "crates/vestige-mcp/src/seed_provider/",
    "crates/vestige-mcp/src/cognitive_kernel/",
];

fn is_enforced_file(rel_path: &str) -> bool {
    if !std::path::Path::new(rel_path)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("rs"))
    {
        return false;
    }
    if rel_path.ends_with("_test.rs")
        || rel_path.contains("/tests/")
        || rel_path.ends_with("/tests.rs")
    {
        return false;
    }
    ENFORCED_PREFIXES.iter().any(|p| rel_path.starts_with(p))
}

/// Scans a single `.rs` file for AST-005 advisory warning literals and env escapes.
pub fn scan_file(rel_path: &str, src: &str, findings: &mut Vec<Finding>) {
    if !is_enforced_file(rel_path) {
        return;
    }

    let tokens = lex_rust(src);
    let mut in_print_macro = false;

    for tok in tokens {
        match &tok.kind {
            TokenKind::Ident(text) => {
                if text == "eprintln" || text == "println" || text == "writeln" {
                    in_print_macro = true;
                }
                let lower = text.to_ascii_lowercase();
                for &(needle, reason) in BANNED_SUBSTRINGS {
                    if lower.contains(&needle.to_ascii_lowercase()) {
                        findings.push(Finding {
                            file: rel_path.to_string(),
                            line: tok.line,
                            rule: AstRule::Ast005NoAdvisoryWarning,
                            detail: format!(
                                "forbidden {reason}; convert to a hard block or remove it"
                            ),
                        });
                    }
                }
            }
            TokenKind::Punct(p) if p == ";" => {
                in_print_macro = false;
            }
            TokenKind::StringLiteral(text) => {
                let lower = text.to_ascii_lowercase();
                for &(needle, reason) in BANNED_SUBSTRINGS {
                    if lower.contains(&needle.to_ascii_lowercase()) {
                        findings.push(Finding {
                            file: rel_path.to_string(),
                            line: tok.line,
                            rule: AstRule::Ast005NoAdvisoryWarning,
                            detail: format!(
                                "forbidden {reason}; convert to a hard block or remove it"
                            ),
                        });
                    }
                }
                if in_print_macro
                    && lower.contains("muted")
                    && (lower.contains("allowing") || lower.contains("dispatch"))
                {
                    findings.push(Finding {
                        file: rel_path.to_string(),
                        line: tok.line,
                        rule: AstRule::Ast005NoAdvisoryWarning,
                        detail: "muted rule printed instead of hard-blocked".to_string(),
                    });
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_advisory_warning_in_hook() {
        let sample = format!(
            "fn f() {{ eprintln!(\"{} (OP-HOOK-TIMEOUT muted): allowing call.\"); }}",
            concat!("Vestige ", "warning")
        );
        let mut out = Vec::new();
        scan_file("crates/vestige-hook/src/main.rs", &sample, &mut out);
        assert!(
            out.len() >= 2,
            "expected advisory warning + muted findings, got {out:?}"
        );
    }

    #[test]
    fn allows_hard_gate_deny_message() {
        let sample =
            r#"fn f() { eprintln!("Vestige gate (OP-HOOK-TIMEOUT): blocked fail-closed."); }"#;
        let mut out = Vec::new();
        scan_file("crates/vestige-hook/src/main.rs", sample, &mut out);
        assert!(out.is_empty(), "unexpected findings: {out:?}");
    }

    #[test]
    fn skips_unit_test_files() {
        let sample = format!(
            "fn t() {{ let s = \"{}\"; }}",
            concat!("Vestige ", "warning")
        );
        let mut out = Vec::new();
        scan_file("crates/vestige-hook/src/main_test.rs", &sample, &mut out);
        assert_eq!(out, [] as [Finding; 0]);
    }
}
