use vestige_ast_audit::fail_open::{
    FailOpenRule, is_security_zone_file, parse_allowlist, scan_rust_source,
};
use vestige_ast_audit::junit::parse_junit_xml;
use vestige_ast_audit::line_ceiling::is_excluded;
use vestige_ast_audit::silent_failures::{scan_added_line, test_module_start};

#[test]
fn silent_failure_scanner_catches_unannotated_and_respects_marker() {
    assert!(scan_added_line("let x = foo().ok();").contains(&"bare-.ok()"));
    assert!(scan_added_line("let x = foo().unwrap_or_default();").contains(&"unwrap_or_default()"));
    assert!(scan_added_line("let _ = write_file();").contains(&"discarded-let-underscore"));
    assert!(scan_added_line("let _ = f.sync_all();").contains(&"discarded-sync_all()"));
    assert!(scan_added_line("} catch (err) { }").contains(&"empty-catch"));
    assert!(scan_added_line("if res.is_ok_and(|v| v > 0) {").contains(&"is_ok_and()"));
    assert!(
        scan_added_line("let g = lock.unwrap_or_else(PoisonError::into_inner);")
            .contains(&"PoisonError::into_inner")
    );
    assert!(
        scan_added_line("let s = serde_json::to_string(&v).unwrap_or_else(|_| String::new());")
            .contains(&"serde_json-unwrap_or")
    );

    assert_eq!(
        scan_added_line("let _ = foo(); // SILENT-OK: benign telemetry"),
        Vec::<&str>::new()
    );
    assert_eq!(
        scan_added_line("// let _ = foo().ok();"),
        Vec::<&str>::new()
    );
    assert_eq!(
        scan_added_line("let value = matches!(res, Ok(Some(_)));"),
        Vec::<&str>::new()
    );
}

#[test]
fn test_module_start_ignores_cfg_test_use_and_finds_inline_mod() {
    let src = r"
#[cfg(test)]
use std::collections::HashMap;

fn prod() {}

#[cfg(test)]
mod tests {
    #[test]
    fn works() {}
}
";
    assert_eq!(test_module_start(src), Some(7));
}

#[test]
fn line_ceiling_exclusions_match_policy() {
    assert!(!is_excluded("crates/vestige-hook/src/main.rs"));
    assert!(is_excluded("crates/vestige-hook/tests/integration.rs"));
    assert!(is_excluded("crates/vestige-hook/src/tests.rs"));
    assert!(is_excluded("crates/vestige-hook/src/constants.rs"));
    assert!(is_excluded("crates/vestige-hook/src/foo_test.rs"));
    assert!(is_excluded("crates/vestige-hook/src/foo_tests.rs"));
    assert!(is_excluded("README.md"));
}

#[test]
fn junit_parser_enforces_nonzero_zero_skips_and_zero_failures() -> Result<(), String> {
    let ok_xml = r#"<?xml version="1.0"?>
<testsuites tests="2" failures="0">
  <testsuite name="suite_a" tests="2" failures="0" errors="0">
    <testcase name="t1"/>
    <testcase name="t2"></testcase>
  </testsuite>
</testsuites>"#;
    let ok_rep = parse_junit_xml(ok_xml)?;
    assert!(ok_rep.is_passing());
    assert_eq!(ok_rep.total_tests, 2);

    let skip_xml = r#"<testsuite name="suite_a" tests="1" failures="0" errors="0">
  <testcase name="skipped_one"><skipped message="ignored"/></testcase>
</testsuite>"#;
    let skip_rep = parse_junit_xml(skip_xml)?;
    assert!(!skip_rep.is_passing());
    assert_eq!(skip_rep.skipped_cases, vec!["suite_a::skipped_one"]);

    let zero_xml = r#"<testsuite name="empty" tests="0" failures="0" errors="0"/>"#;
    let zero_rep = parse_junit_xml(zero_xml)?;
    assert!(!zero_rep.is_passing());

    let fail_xml = r#"<testsuite name="bad" tests="1" failures="1" errors="0"/>"#;
    let fail_rep = parse_junit_xml(fail_xml)?;
    assert!(!fail_rep.is_passing());
    Ok(())
}

#[test]
fn fail_open_audit_enforces_rules_a_b_c_d_without_silent_ok_bypass() {
    assert!(is_security_zone_file("crates/vestige-hook/src/main.rs"));
    assert!(is_security_zone_file(
        "crates/vestige-mcp/src/tools/reflex/state_io.rs"
    ));
    assert!(is_security_zone_file("crates/strata/src/log.rs"));
    assert!(!is_security_zone_file(
        "crates/vestige-hook/src/foo_test.rs"
    ));
    assert!(!is_security_zone_file("crates/xtask/src/main.rs"));

    let allow = parse_allowlist(
        "# comment\npaths = [\n  \"crates/vestige-hook/src/main/stop_rules/ablate.rs\",\n]\n",
    );
    assert!(allow.contains("crates/vestige-hook/src/main/stop_rules/ablate.rs"));

    let bad = r"
fn demo() {
    let _ = append_receipt(a); // SILENT-OK: must NOT bypass fail-open gate
    let _ = fs::remove_file(p);
    let _a = try_global_for(storage).ok();
    let _b = serde_json::to_string(&r).ok();
    let _c = u64::try_from(n).ok();
    let _d = match res { Ok(v) => Some(v), Err(_) => None };
    let _e = match res { Ok(_) => true, Err(_) => true };
    let _f = serde_json::from_str::<Vec<String>>(&raw).unwrap_or_default();
    let _g = try_load().unwrap_or(false);
    let _h = u64::try_from(n).unwrap_or(0);
}
";
    let mut findings = Vec::new();
    scan_rust_source("crates/vestige-hook/src/demo.rs", bad, &mut findings);
    let rules: Vec<FailOpenRule> = findings.iter().map(|f| f.rule).collect();
    assert_eq!(
        rules
            .iter()
            .filter(|&&r| r == FailOpenRule::RuleALetUnderscore)
            .count(),
        1
    );
    assert_eq!(
        rules
            .iter()
            .filter(|&&r| r == FailOpenRule::RuleBOkOnSecurityCall)
            .count(),
        2
    );
    assert_eq!(
        rules
            .iter()
            .filter(|&&r| r == FailOpenRule::RuleCErrSwallow)
            .count(),
        2
    );
    assert_eq!(
        rules
            .iter()
            .filter(|&&r| r == FailOpenRule::RuleDUnwrapOrOnFallible)
            .count(),
        2
    );
}
