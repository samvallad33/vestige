//! Vestige Deterministic GitHub Bot Fleet Engines (Shield, Bisector, Hygiene).

use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::walk_verify::biscepter::{
    CommitRiskSignals, score_commit_prior_q16, simulate_uniform_probes, simulate_weighted_probes,
    weighted_median_pivot,
};

fn git_stdout(repo: &Path, args: &[&str]) -> Result<String, String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args([
            "-c",
            "core.fsmonitor=false",
            "-c",
            "color.ui=false",
            "-c",
            "diff.external=",
        ])
        .args(args)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("failed to run git {args:?}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn jstr<'a>(v: &'a Value, k: &str, def: &'a str) -> &'a str {
    v.get(k).and_then(Value::as_str).unwrap_or(def)
}

fn ju64(v: &Value, k: &str, def: u64) -> u64 {
    v.get(k).and_then(Value::as_u64).unwrap_or(def)
}

fn prefix(s: &str, n: usize) -> &str {
    s.get(..n).unwrap_or(s)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ConcealmentHit {
    pub kind: &'static str,
    pub codepoint: String,
    pub char_offset: usize,
}

pub fn scan_concealed_unicode(text: &str) -> Vec<ConcealmentHit> {
    let mut hits = Vec::new();
    for (idx, ch) in text.chars().enumerate() {
        let cp = u32::from(ch);
        let kind = match cp {
            0xE0000..=0xE007F => Some("UNICODE_TAG_SMUGGLING"),
            0x202A..=0x202E | 0x2066..=0x2069 | 0x200E | 0x200F => Some("BIDI_OVERRIDE_TROJAN"),
            0x200B | 0x200C | 0x200D | 0x2060 => Some("ZERO_WIDTH_STEALTH"),
            0xFEFF if idx > 0 => Some("ZERO_WIDTH_STEALTH"),
            _ => None,
        };
        if let Some(kind) = kind {
            hits.push(ConcealmentHit {
                kind,
                codepoint: format!("U+{cp:04X}"),
                char_offset: idx,
            });
            if hits.len() >= 32 {
                break;
            }
        }
    }
    hits
}

fn is_biba_high_integrity_path(path: &str) -> bool {
    // hardcode-scan: protocol (control-plane file paths for Biba integrity boundary)
    const EXACT_OR_PREFIX: &[&str] = &[
        ".github/workflows/",
        ".git/hooks/",
        "AGENTS.md",
        "CLAUDE.md",
        ".cursorrules",
        ".clinerules",
        "rust-toolchain.toml",
        "clippy.toml",
        "deny.toml",
        "Cargo.toml",
        "agents/",
        "scripts/hardcode_scan.sh",
        "scripts/hardcode_scan_selftest.sh",
        "scripts/quality_gate.sh",
        "scripts/quality_gate_nightly.sh",
    ];
    let norm = path.replace('\\', "/");
    EXACT_OR_PREFIX
        .iter()
        .any(|p| norm == *p || norm.starts_with(p) || norm.ends_with(&format!("/{p}")))
}

pub fn scan_rust_iron_wall_alerts(line: &str) -> Vec<(&'static str, &'static str)> {
    let t = line.trim();
    if t.is_empty() || t.starts_with("//") || t.starts_with("/*") || t.starts_with('*') {
        return Vec::new();
    }
    let mut alerts = Vec::new();
    if (t.contains("#[allow(") || t.contains("#![allow("))
        && (t.contains("clippy::all") || t.contains("allow(warnings)") || !t.contains("reason"))
    {
        alerts.push((
            "VST-RS-ALLOW-001",
            "Suppression attribute without `reason = \"...\"` or blanket `allow(clippy::all)`/`allow(warnings)` weakens the Iron Wall.",
        ));
    }
    if t.contains("todo!()") || t.contains("unimplemented!()") {
        alerts.push((
            "VST-RS-STUB-001",
            "Incomplete stub macro (`todo!()`/`unimplemented!()`) panics at runtime.",
        ));
    }
    if t.contains("std::mem::forget(")
        || (t.contains("unsafe {") && !t.to_ascii_uppercase().contains("// SAFETY:"))
    {
        alerts.push((
            "VST-RS-UNSAFE-001",
            "Undocumented `unsafe` block or `std::mem::forget(...)` detected; document invariant with `// SAFETY:` or use `ManuallyDrop`.",
        ));
    }
    if (t.contains(".sort_by(") || t.contains(".sort_unstable_by("))
        && t.contains("partial_cmp")
        && !t.contains("total_cmp")
    {
        alerts.push((
            "VST-RS-SORT-001",
            "Float sort comparator using `partial_cmp` can panic on NaN; use `f64::total_cmp` / `f32::total_cmp`.",
        ));
    }
    if t.contains(".unwrap()") && !t.contains("//") && !t.starts_with("#[test") {
        alerts.push((
            "VST-RS-UNWRAP-001",
            "Unchecked `.unwrap()` in added Rust code can panic in production; propagate error or document invariant.",
        ));
    }
    alerts
}

pub fn scan_unsafe_rust_utf8_slices(line: &str) -> Vec<String> {
    const SAFE_HINTS: &[&str] = &[
        "floor_char_boundary",
        "ceil_char_boundary",
        "is_char_boundary",
        ".as_bytes()",
        ".into_bytes()",
        ".bytes()",
    ];
    // hardcode-scan: protocol (Rust AST byte/slice identifier tokens)
    const SAFE_LEAVES: &[&str] = &[
        "byte", "buf", "digest", "hex", "hash", "sha", "vec", "arr", "slice", "turns", "sess",
        "items", "args", "ids",
    ];
    let trimmed = line.trim();
    if trimmed.is_empty()
        || trimmed.starts_with("//")
        || trimmed.starts_with("/*")
        || trimmed.starts_with('*')
        || SAFE_HINTS.iter().any(|h| trimmed.contains(h))
    {
        return Vec::new();
    }

    let bytes = trimmed.as_bytes();
    let mut findings = Vec::new();
    let mut i = 0usize;
    while let Some(&byte_i) = bytes.get(i) {
        if byte_i == b'&' {
            let start = i + 1;
            let mut j = start;
            while let Some(&byte_j) = bytes.get(j)
                && (byte_j.is_ascii_alphanumeric() || byte_j == b'_' || byte_j == b'.')
            {
                j += 1;
            }
            if j > start
                && bytes.get(j).copied() == Some(b'[')
                && let Some(expr) = trimmed.get(start..j)
                && let Some(after_open) = trimmed.get(j + 1..)
                && let Some(close_rel) = after_open.find(']')
                && let Some(inner_raw) = after_open.get(..close_rel)
            {
                let ident_leaf = expr.rsplit('.').next().unwrap_or(expr).to_ascii_lowercase();
                let inner = inner_raw.trim();
                if !SAFE_LEAVES.iter().any(|s| ident_leaf.contains(s)) && inner.contains("..") {
                    let is_len_sub = inner.contains(".len()")
                        && (inner.contains('-') || inner.contains("saturating_sub"));
                    let has_byte_bound =
                        inner
                            .split("..")
                            .filter(|part| !part.is_empty())
                            .any(|part| {
                                let p = part.trim().trim_start_matches('=');
                                p.parse::<usize>().is_ok_and(|n| n >= 4) || p.contains(".min(")
                            });
                    if is_len_sub || has_byte_bound {
                        findings.push(format!("&{expr}[{inner}]"));
                    }
                }
                i = j + 1 + close_rel + 1;
                continue;
            }
        }
        i += 1;
    }
    findings
}

pub fn scan_python_mutable_defaults(line: &str) -> Option<&'static str> {
    let t = line.trim();
    ((t.starts_with("def ") || t.starts_with("async def "))
        && (t.contains("=[]") || t.contains("= []") || t.contains("={}") || t.contains("= {}")))
    .then_some("Python mutable default argument (`=[]` / `={}`) shares state across calls; default to `None`.")
}

pub fn scan_typescript_unsafe_bypasses(line: &str) -> Option<&'static str> {
    let t = line.trim();
    if t.contains("@ts-ignore") || t.contains("@ts-nocheck") {
        Some(
            "TypeScript compiler suppression (`@ts-ignore`/`@ts-nocheck`) hides type errors; use explicit types or `@ts-expect-error` with rationale.",
        )
    } else if !t.starts_with("//") && t.contains(" as any") {
        Some(
            "Unsafe TypeScript cast (`as any`) disables static type checking; narrow with `unknown` or a type guard.",
        )
    } else {
        None
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ShieldReport {
    pub base_sha: String,
    pub head_sha: String,
    pub files_scanned: usize,
    pub added_lines_scanned: usize,
    pub blocked: bool,
    pub unicode_findings: Vec<Value>,
    pub secret_findings: Vec<Value>,
    pub utf8_slice_alerts: Vec<Value>,
    pub language_rule_alerts: Vec<Value>,
    pub biba_touches: Vec<String>,
    pub proof_digest_blake3: String,
}

pub fn run_shield_audit(repo: &Path, base: &str, head: &str) -> Result<ShieldReport, String> {
    if !repo.is_dir() {
        return Err(format!("repo '{}' is not a directory", repo.display()));
    }
    let base_sha = git_stdout(repo, &["rev-parse", base])?
        .trim()
        .to_ascii_lowercase();
    let head_sha = git_stdout(repo, &["rev-parse", head])?
        .trim()
        .to_ascii_lowercase();
    let diff = git_stdout(
        repo,
        &[
            "diff",
            "-U0",
            "--no-ext-diff",
            "--no-color",
            &base_sha,
            &head_sha,
        ],
    )?;

    let mut current_file = String::new();
    let mut current_line: u32 = 0;
    let mut files_seen: HashSet<String> = HashSet::new();
    let mut added_lines_scanned: usize = 0;
    let mut unicode_findings: Vec<Value> = Vec::new();
    let mut secret_findings: Vec<Value> = Vec::new();
    let mut utf8_slice_alerts: Vec<Value> = Vec::new();
    let mut language_rule_alerts: Vec<Value> = Vec::new();
    let mut biba_touches: Vec<String> = Vec::new();

    for line in diff.lines() {
        if let Some(rest) = line.strip_prefix("+++ b/") {
            current_file = rest.to_string();
            if files_seen.insert(current_file.clone()) && is_biba_high_integrity_path(&current_file)
            {
                biba_touches.push(current_file.clone());
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("@@ ") {
            if let Some(plus) = rest.split_whitespace().find(|w| w.starts_with('+')) {
                let start_str = plus
                    .strip_prefix('+')
                    .unwrap_or(plus)
                    .split(',')
                    .next()
                    .unwrap_or("0");
                current_line = start_str.parse::<u32>().unwrap_or(0);
            }
            continue;
        }
        if let Some(added) = line.strip_prefix('+')
            && !line.starts_with("+++")
            && !current_file.is_empty()
        {
            added_lines_scanned += 1;
            for h in scan_concealed_unicode(added) {
                unicode_findings.push(json!({
                    "file": current_file, "line": current_line, "kind": h.kind,
                    "codepoint": h.codepoint, "char_offset": h.char_offset,
                }));
            }
            for f in vestige_core::scan_secrets(added) {
                if f.blocks_ingestion() {
                    secret_findings.push(json!({
                        "file": current_file, "line": current_line, "kind": f.kind.as_str(),
                    }));
                }
            }
            let ext = Path::new(&current_file).extension();
            if ext.is_some_and(|e| e.eq_ignore_ascii_case("rs")) {
                for expr in scan_unsafe_rust_utf8_slices(added) {
                    utf8_slice_alerts.push(json!({
                        "file": current_file, "line": current_line, "pattern": expr,
                        "fix": "Use floor_char_boundary(...) or chars().take(...)",
                    }));
                }
                for (rule_id, msg) in scan_rust_iron_wall_alerts(added) {
                    language_rule_alerts.push(json!({
                        "file": current_file, "line": current_line, "rule_id": rule_id, "message": msg,
                    }));
                }
            } else if ext.is_some_and(|e| e.eq_ignore_ascii_case("py"))
                && let Some(msg) = scan_python_mutable_defaults(added)
            {
                language_rule_alerts.push(json!({
                    "file": current_file, "line": current_line, "rule_id": "VST-PY-MUTDEF-001", "message": msg,
                }));
            } else if ext
                .is_some_and(|e| e.eq_ignore_ascii_case("ts") || e.eq_ignore_ascii_case("tsx"))
                && let Some(msg) = scan_typescript_unsafe_bypasses(added)
            {
                language_rule_alerts.push(json!({
                    "file": current_file, "line": current_line, "rule_id": "VST-TS-UNSAFE-001", "message": msg,
                }));
            }
            current_line = current_line.saturating_add(1);
        }
    }

    biba_touches.sort();
    let blocked = !unicode_findings.is_empty() || !secret_findings.is_empty();
    let digest_input = format!(
        "shield:{base_sha}..{head_sha}:files={}:lines={added_lines_scanned}:unicode={}:secrets={}:utf8_slices={}:lang_rules={}:biba={}",
        files_seen.len(),
        unicode_findings.len(),
        secret_findings.len(),
        utf8_slice_alerts.len(),
        language_rule_alerts.len(),
        biba_touches.len()
    );
    Ok(ShieldReport {
        base_sha,
        head_sha,
        files_scanned: files_seen.len(),
        added_lines_scanned,
        blocked,
        unicode_findings,
        secret_findings,
        utf8_slice_alerts,
        language_rule_alerts,
        biba_touches,
        proof_digest_blake3: blake3::hash(digest_input.as_bytes()).to_hex().to_string(),
    })
}

pub fn render_shield_markdown(report: &ShieldReport) -> String {
    let badge = if report.blocked {
        "🔴 **BLOCKED — CONCEALMENT OR SECRET VIOLATION**"
    } else if !report.utf8_slice_alerts.is_empty() || !report.language_rule_alerts.is_empty() {
        "🟡 **CLEAN WITH IRON WALL / LANGUAGE SAFETY WARNINGS**"
    } else if report.biba_touches.is_empty() {
        "🟢 **VERIFIED CLEAN**"
    } else {
        "🟡 **CLEAN (BIBA HIGH-INTEGRITY FILES MODIFIED — OWNER REVIEW RECOMMENDED)**"
    };
    let mut md = format!(
        "<!-- vestige-shield -->\n## 🛡️ Vestige Concealment & Biba Integrity Shield\n\n\
         **Status:** {badge}\n\n\
         | Check | Count |\n| :--- | :--- |\n\
         | **Added Lines Scanned** | {} across {} files |\n\
         | **Invisible Unicode / Trojan Bidi Smuggling** | **{}** |\n\
         | **Hard-Block Secret Patterns** | **{}** |\n\
         | **Rust Raw UTF-8 Byte-Slice Panic Alerts** | **{}** |\n\
         | **Language & Iron Wall Alerts** | **{}** |\n\
         | **Biba High-Integrity Control-Plane Touches** | **{}** |\n\
         | **BLAKE3 Shield Digest** | `{}` |\n\n",
        report.added_lines_scanned,
        report.files_scanned,
        report.unicode_findings.len(),
        report.secret_findings.len(),
        report.utf8_slice_alerts.len(),
        report.language_rule_alerts.len(),
        report.biba_touches.len(),
        prefix(&report.proof_digest_blake3, 24),
    );

    if !report.unicode_findings.is_empty() {
        md.push_str("### 🚨 Concealed Unicode / Trojan Source Findings\n\n| File:Line | Attack Class | Codepoint |\n| :--- | :--- | :--- |\n");
        for h in report.unicode_findings.iter().take(25) {
            let _ = writeln!(
                md,
                "| `{}:{}` | `{}` | `{}` |",
                jstr(h, "file", "?"),
                ju64(h, "line", 0),
                jstr(h, "kind", "?"),
                jstr(h, "codepoint", "?"),
            );
        }
        md.push('\n');
    }
    if !report.secret_findings.is_empty() {
        md.push_str("### 🔐 Secret-Pattern Findings *(values redacted)*\n\n| File:Line | Pattern Kind |\n| :--- | :--- |\n");
        for s in report.secret_findings.iter().take(25) {
            let _ = writeln!(
                md,
                "| `{}:{}` | `{}` |",
                jstr(s, "file", "?"),
                ju64(s, "line", 0),
                jstr(s, "kind", "?"),
            );
        }
        md.push('\n');
    }
    if !report.utf8_slice_alerts.is_empty() {
        md.push_str("### 🦀 Rust UTF-8 Byte-Slice Panic Alerts\n\n| File:Line | Unsafe Slice Pattern | Deterministic Fix |\n| :--- | :--- | :--- |\n");
        for a in report.utf8_slice_alerts.iter().take(25) {
            let _ = writeln!(
                md,
                "| `{}:{}` | `{}` | {} |",
                jstr(a, "file", "?"),
                ju64(a, "line", 0),
                jstr(a, "pattern", "?"),
                jstr(a, "fix", "Use floor_char_boundary"),
            );
        }
        md.push('\n');
    }
    if !report.language_rule_alerts.is_empty() {
        md.push_str("### 🛡️ Rust Iron Wall & Language Safety Alerts\n\n| File:Line | Rule ID | Diagnostic |\n| :--- | :--- | :--- |\n");
        for a in report.language_rule_alerts.iter().take(25) {
            let _ = writeln!(
                md,
                "| `{}:{}` | `{}` | {} |",
                jstr(a, "file", "?"),
                ju64(a, "line", 0),
                jstr(a, "rule_id", "VST-LANG-001"),
                jstr(a, "message", "Language rule alert"),
            );
        }
        md.push('\n');
    }
    if !report.biba_touches.is_empty() {
        md.push_str("### 🔒 Biba High-Integrity Control-Plane Files Modified\n\n");
        for f in &report.biba_touches {
            let _ = writeln!(md, "- `{f}`");
        }
        md.push('\n');
    }
    md.push_str("---\n*Verified 100% deterministically by **Vestige Shield** — zero LLMs, zero cloud, \\$0.00.*\n");
    md
}

pub fn render_shield_sarif(report: &ShieldReport) -> Value {
    let sarif_item = |rule_id: &str, level: &str, text: String, uri: &str, line: u64| {
        json!({
            "ruleId": rule_id,
            "level": level,
            "message": { "text": text },
            "locations": [{
                "physicalLocation": {
                    "artifactLocation": { "uri": uri },
                    "region": { "startLine": line }
                }
            }]
        })
    };
    let mut results: Vec<Value> = Vec::new();
    for h in &report.unicode_findings {
        results.push(sarif_item(
            "VST-UNICODE-001",
            "error",
            format!(
                "Concealed Unicode / Trojan Source character detected ({}, {}).",
                jstr(h, "kind", "UNICODE_CONCEALMENT"),
                jstr(h, "codepoint", "?")
            ),
            jstr(h, "file", "unknown"),
            ju64(h, "line", 1).max(1),
        ));
    }
    for s in &report.secret_findings {
        results.push(sarif_item(
            "VST-SECRET-001",
            "error",
            format!(
                "Hard-block secret pattern detected ({}; value redacted).",
                jstr(s, "kind", "secret")
            ),
            jstr(s, "file", "unknown"),
            ju64(s, "line", 1).max(1),
        ));
    }
    for a in &report.utf8_slice_alerts {
        results.push(sarif_item(
            "VST-UTF8-SLICE-001",
            "warning",
            format!(
                "Raw UTF-8 byte-index slice `{}` may panic on multibyte characters. {}",
                jstr(a, "pattern", "?"),
                jstr(a, "fix", "Use floor_char_boundary(...)")
            ),
            jstr(a, "file", "unknown"),
            ju64(a, "line", 1).max(1),
        ));
    }
    for a in &report.language_rule_alerts {
        results.push(sarif_item(
            jstr(a, "rule_id", "VST-LANG-001"),
            "warning",
            jstr(a, "message", "Language rule alert").to_string(),
            jstr(a, "file", "unknown"),
            ju64(a, "line", 1).max(1),
        ));
    }
    for path in &report.biba_touches {
        results.push(sarif_item(
            "VST-BIBA-001",
            "note",
            format!("Biba high-integrity control-plane file modified: `{path}`. Owner review recommended."),
            path,
            1,
        ));
    }
    // hardcode-scan: protocol (SARIF 2.1.0 reportingDescriptor level enum names)
    let rules: Vec<Value> = [
        ("VST-UNICODE-001", "ConcealedUnicodeSmuggling", "error", "Invisible Unicode TAG, Trojan Bidi override, or zero-width stealth character"),
        ("VST-SECRET-001", "HardBlockSecretPattern", "error", "Credential or private key pattern detected in added diff lines"),
        ("VST-UTF8-SLICE-001", "UnsafeRustUtf8ByteSlice", "warning", "Raw UTF-8 byte-index string slice in Rust that panics on multibyte characters"),
        ("VST-PY-MUTDEF-001", "PythonMutableDefaultArgument", "warning", "Mutable list or dict literal used as a Python function default argument"),
        ("VST-TS-UNSAFE-001", "TypeScriptSafetyBypass", "warning", "TypeScript @ts-ignore, @ts-nocheck, or unsafe `as any` type cast"),
        ("VST-RS-ALLOW-001", "RustAllowWithoutReason", "warning", "Rust #[allow(...)] attribute missing reason = \"...\" or blanket clippy::all suppression"),
        ("VST-RS-STUB-001", "RustUnimplementedStubMacro", "warning", "Rust todo!() or unimplemented!() panic stub macro in diff"),
        ("VST-RS-UNSAFE-001", "RustUndocumentedUnsafeOrForget", "warning", "Rust unsafe block missing // SAFETY: invariant or std::mem::forget call"),
        ("VST-RS-SORT-001", "RustFloatPartialCmpSort", "warning", "Rust float sort using partial_cmp instead of total_cmp"),
        ("VST-RS-UNWRAP-001", "RustUncheckedUnwrap", "warning", "Rust .unwrap() call in non-test diff line"),
        ("VST-BIBA-001", "BibaControlPlaneModification", "note", "High-integrity CI workflow, hook, toolchain, or agent rule file modified"),
    ]
    .into_iter()
    .map(|(id, name, level, desc)| {
        json!({
            "id": id,
            "name": name,
            "shortDescription": { "text": desc },
            "defaultConfiguration": { "level": level }
        })
    })
    .collect();
    json!({
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [{
            "tool": {
                "driver": {
                    "name": "Vestige Shield",
                    "version": env!("CARGO_PKG_VERSION"),
                    "informationUri": "https://github.com/samvallad33/vestige",
                    "rules": rules
                }
            },
            "properties": {
                "baseSha": report.base_sha,
                "headSha": report.head_sha,
                "blocked": report.blocked,
                "proofDigestBlake3": report.proof_digest_blake3
            },
            "results": results
        }]
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct BisectPlanCandidate {
    pub index_oldest_first: usize,
    pub sha: String,
    pub author: String,
    pub subject: String,
    pub prior_weight_q16: u64,
    pub touches_failing_anchor: bool,
    pub oscillation_neighbor: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct BisectPlanReport {
    pub good_sha: String,
    pub bad_sha: String,
    pub total_commits: usize,
    pub recommended_pivot: Option<BisectPlanCandidate>,
    pub top_suspects: Vec<BisectPlanCandidate>,
    pub expected_biscepter_probes_top1: usize,
    pub uniform_bisect_probes_top1: usize,
    pub proof_digest_blake3: String,
}

pub fn run_bisect_plan(
    repo: &Path,
    good: &str,
    bad: &str,
    failing_files: &[String],
) -> Result<BisectPlanReport, String> {
    if !repo.is_dir() {
        return Err(format!("repo '{}' is not a directory", repo.display()));
    }
    let good_sha = git_stdout(repo, &["rev-parse", good])?
        .trim()
        .to_ascii_lowercase();
    let bad_sha = git_stdout(repo, &["rev-parse", bad])?
        .trim()
        .to_ascii_lowercase();
    let range = format!("{good_sha}..{bad_sha}");
    let shas: Vec<String> = git_stdout(repo, &["rev-list", "--reverse", "--no-merges", &range])?
        .lines()
        .map(str::trim)
        .filter(|s| s.len() == 40)
        .map(str::to_ascii_lowercase)
        .collect();
    let norm_failing: Vec<String> = failing_files
        .iter()
        .map(|f| {
            f.trim()
                .replace('\\', "/")
                .trim_start_matches("./")
                .to_string()
        })
        .filter(|f| !f.is_empty())
        .collect();

    let total = shas.len();
    let mut candidates = Vec::with_capacity(total);
    let mut weights = Vec::with_capacity(total);

    for (idx, sha) in shas.iter().enumerate() {
        let meta = git_stdout(repo, &["show", "-s", "--format=%an\t%s", sha]).unwrap_or_default();
        let (author, subject) = meta.trim().split_once('\t').map_or_else(
            || ("unknown".to_string(), String::new()),
            |(a, s)| (a.to_string(), s.to_string()),
        );
        let touched_files: Vec<String> = git_stdout(
            repo,
            &["diff-tree", "--no-commit-id", "--name-only", "-r", sha],
        )
        .unwrap_or_default()
        .lines()
        .map(|l| l.trim().replace('\\', "/"))
        .filter(|l| !l.is_empty())
        .collect();
        let touches_failing_anchor = !norm_failing.is_empty()
            && touched_files.iter().any(|tf| {
                norm_failing
                    .iter()
                    .any(|ff| tf == ff || tf.ends_with(&format!("/{ff}")))
            });
        let lower_subj = subject.to_ascii_lowercase();
        let oscillation_neighbor = lower_subj.starts_with("revert ")
            || lower_subj.contains("fix(")
            || lower_subj.starts_with("fix:");
        let w = score_commit_prior_q16(&CommitRiskSignals {
            age_from_bad: total.saturating_sub(1).saturating_sub(idx),
            touches_failing_anchor,
            unwitnessed: git_stdout(
                repo,
                &["notes", "--ref=refs/notes/vestige-proof", "show", sha],
            )
            .is_err(),
            oscillation_neighbor,
            bad_outcomes: 0,
            good_outcomes: 0,
        });
        weights.push(w);
        candidates.push(BisectPlanCandidate {
            index_oldest_first: idx,
            sha: sha.clone(),
            author,
            subject,
            prior_weight_q16: w,
            touches_failing_anchor,
            oscillation_neighbor,
        });
    }

    let pivot_idx = weighted_median_pivot(&weights);
    let recommended_pivot = pivot_idx.and_then(|i| candidates.get(i).cloned());
    let mut ranked = candidates;
    ranked.sort_by(|a, b| {
        b.prior_weight_q16
            .cmp(&a.prior_weight_q16)
            .then(b.index_oldest_first.cmp(&a.index_oldest_first))
    });
    ranked.truncate(10);

    let top1_idx = ranked.first().map_or(0, |c| c.index_oldest_first);
    let expected_biscepter_probes_top1 = simulate_weighted_probes(&weights, top1_idx);
    let uniform_bisect_probes_top1 = simulate_uniform_probes(total, top1_idx);
    let digest_input = format!(
        "bisect-plan:{good_sha}..{bad_sha}:n={total}:pivot={}:probes={expected_biscepter_probes_top1}/{uniform_bisect_probes_top1}",
        pivot_idx.unwrap_or(0)
    );
    Ok(BisectPlanReport {
        good_sha,
        bad_sha,
        total_commits: total,
        recommended_pivot,
        top_suspects: ranked,
        expected_biscepter_probes_top1,
        uniform_bisect_probes_top1,
        proof_digest_blake3: blake3::hash(digest_input.as_bytes()).to_hex().to_string(),
    })
}

pub fn render_bisect_plan_markdown(report: &BisectPlanReport) -> String {
    let mut md = format!(
        "<!-- vestige-bisector -->\n## 🎯 Vestige Bisector — BISCEPTER Q16.16 Red-Main Triage\n\n\
         | Metric | Value |\n| :--- | :--- |\n\
         | **Range (`good..bad`)** | `{}..{}` ({} commits) |\n",
        prefix(&report.good_sha, 8),
        prefix(&report.bad_sha, 8),
        report.total_commits
    );
    if let Some(ref p) = report.recommended_pivot {
        let _ = writeln!(
            md,
            "| **Recommended BISCEPTER First Pivot** | `{}` (#{}/{}) — {} |",
            prefix(&p.sha, 8),
            p.index_oldest_first + 1,
            report.total_commits,
            p.subject.replace('|', "\\|")
        );
    }
    let _ = writeln!(
        md,
        "| **Probes to Top-1 Suspect (BISCEPTER vs 50/50)** | **{}** vs **{}** |\n\
         | **BLAKE3 Plan Digest** | `{}` |\n",
        report.expected_biscepter_probes_top1,
        report.uniform_bisect_probes_top1,
        prefix(&report.proof_digest_blake3, 24)
    );

    if !report.top_suspects.is_empty() {
        md.push_str("### 🔬 Top Ranked Suspects (Deterministic Q16.16 Mass)\n\n| Rank | Commit | Q16 Mass | Anchor Hit | Author | Subject |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n");
        for (i, c) in report.top_suspects.iter().enumerate() {
            let _ = writeln!(
                md,
                "| #{} | `{}` | `{}` | {} | {} | {} |",
                i + 1,
                prefix(&c.sha, 8),
                c.prior_weight_q16,
                if c.touches_failing_anchor { "YES" } else { "-" },
                c.author,
                c.subject.replace('|', "\\|")
            );
        }
        md.push('\n');
    }
    let _ = writeln!(
        md,
        "### ▶️ Run Deterministic Proof Locally\n\n```sh\n\
         vestige prove --repo . --good {} --bad {} --test <repro-script>\n\
         ```\n\n---\n*Computed offline by **Vestige Bisector (BISCEPTER Q16.16)** — zero LLMs, zero cloud, \\$0.00.*",
        prefix(&report.good_sha, 10),
        prefix(&report.bad_sha, 10)
    );
    md
}

#[derive(Debug, Clone, Serialize)]
pub struct HygieneReport {
    pub commits_scanned: usize,
    pub hygiene_score: u32,
    pub oscillation_hotspots: Vec<Value>,
    pub rule_file_audits: Vec<Value>,
    pub proof_digest_blake3: String,
}

fn strip_vestige_projection_fence(content: &str) -> String {
    let mut out = String::new();
    let mut inside = false;
    for line in content.lines() {
        if line.contains("vestige:projection:begin") {
            inside = true;
        } else if line.contains("vestige:projection:end") {
            inside = false;
        } else if !inside {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn extract_cited_repo_paths(text: &str) -> Vec<String> {
    // hardcode-scan: protocol (source/config file extensions for dead-reference auditing)
    const EXTS: &[&str] = &[
        ".rs", ".ts", ".tsx", ".js", ".svelte", ".py", ".sh", ".toml", ".yml", ".yaml", ".md",
    ];
    let mut out = Vec::new();
    for raw in text.split_whitespace() {
        let cleaned = raw.trim_end_matches('.').trim_matches(|c: char| {
            matches!(
                c,
                '`' | '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '<' | '>'
            )
        });
        if cleaned.contains("://") || !cleaned.contains('/') || cleaned.starts_with('/') {
            continue;
        }
        let path_part = cleaned
            .rsplit_once(':')
            .map_or(cleaned, |(l, _)| l)
            .split('#')
            .next()
            .unwrap_or(cleaned)
            .strip_prefix("./")
            .unwrap_or(cleaned);
        if path_part.contains('*') || path_part.contains('<') || path_part.contains('{') {
            continue;
        }
        let lower = path_part.to_ascii_lowercase();
        if EXTS.iter().any(|e| lower.ends_with(e))
            && !out.iter().any(|existing| existing == path_part)
        {
            out.push(path_part.to_string());
        }
    }
    out
}

pub fn run_hygiene_audit(repo: &Path, max_commits: usize) -> Result<HygieneReport, String> {
    const SEP: &str = "---VESTIGE-HYGIENE-SEP---";
    // hardcode-scan: protocol (standard agent instruction rule filenames)
    const RULE_FILES: &[&str] = &["AGENTS.md", "CLAUDE.md", ".cursorrules"];

    if !repo.is_dir() {
        return Err(format!("repo '{}' is not a directory", repo.display()));
    }
    let limit = max_commits.clamp(10, 2000);
    let log = git_stdout(
        repo,
        &[
            "log",
            "-n",
            &limit.to_string(),
            "--no-merges",
            "--name-only",
            &format!("--format={SEP}%H%x09%s"),
        ],
    )?;

    let mut commits_scanned = 0usize;
    let mut file_reverts: BTreeMap<String, usize> = BTreeMap::new();
    let mut file_fixes: BTreeMap<String, usize> = BTreeMap::new();
    let mut file_touches: BTreeMap<String, usize> = BTreeMap::new();

    for block in log.split(SEP).skip(1) {
        let mut lines = block.lines();
        let Some(header) = lines.next() else {
            continue;
        };
        commits_scanned += 1;
        let lower = header
            .split_once('\t')
            .map_or("", |(_, s)| s)
            .trim()
            .to_ascii_lowercase();
        let is_revert = lower.starts_with("revert ") || lower.contains("revert \"");
        let is_fix = lower.starts_with("fix:") || lower.starts_with("fix(");
        for file in lines.map(str::trim).filter(|l| !l.is_empty()) {
            *file_touches.entry(file.to_string()).or_insert(0) += 1;
            if is_revert {
                *file_reverts.entry(file.to_string()).or_insert(0) += 1;
            }
            if is_fix {
                *file_fixes.entry(file.to_string()).or_insert(0) += 1;
            }
        }
    }

    let mut hotspots: Vec<(usize, usize, usize, String)> = file_touches
        .into_iter()
        .filter_map(|(file, touches)| {
            if !repo.join(&file).is_file() {
                return None;
            }
            let rev = *file_reverts.get(&file).unwrap_or(&0);
            let fix = *file_fixes.get(&file).unwrap_or(&0);
            (rev >= 1 || fix >= 4).then_some((rev * 10 + fix, rev, touches, file))
        })
        .collect();
    hotspots.sort_by(|a, b| b.0.cmp(&a.0).then(a.3.cmp(&b.3)));

    let oscillation_hotspots: Vec<Value> = hotspots
        .into_iter()
        .take(12)
        .map(|(risk, reverts, total_touches, file)| {
            json!({
                "file": file,
                "reverts": reverts,
                "fixes": *file_fixes.get(&file).unwrap_or(&0),
                "total_touches": total_touches,
                "oscillation_risk": risk,
            })
        })
        .collect();

    let mut rule_file_audits = Vec::new();
    let mut penalty: u32 = 0;
    for name in RULE_FILES {
        let full: PathBuf = repo.join(name);
        if !full.is_file() {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&full) else {
            continue;
        };
        let authored = strip_vestige_projection_fence(&raw);
        let authored_lines = authored.lines().count();
        let bloated = authored_lines > 250;
        if bloated {
            penalty = penalty.saturating_add(15);
        }
        let dead_refs: Vec<String> = extract_cited_repo_paths(&authored)
            .into_iter()
            .filter(|p| !repo.join(p).exists())
            .collect();
        penalty = penalty.saturating_add(
            u32::try_from(dead_refs.len())
                .unwrap_or(u32::MAX)
                .saturating_mul(5),
        );
        rule_file_audits.push(json!({
            "file": name,
            "authored_lines": authored_lines,
            "bloated": bloated,
            "dead_file_refs": dead_refs,
            "status": if !dead_refs.is_empty() {
                "STALE_DEAD_FILE_REFS"
            } else if bloated {
                "CONTEXT_ROT_BLOATED"
            } else {
                "HEALTHY"
            },
        }));
    }

    let revert_hotspot_count = u32::try_from(
        oscillation_hotspots
            .iter()
            .filter(|h| ju64(h, "reverts", 0) >= 1)
            .count(),
    )
    .unwrap_or(u32::MAX);
    let hygiene_score =
        100u32.saturating_sub(penalty.saturating_add(revert_hotspot_count.saturating_mul(5)));
    let digest_input = format!(
        "hygiene:commits={commits_scanned}:score={hygiene_score}:hotspots={}:rules={}",
        oscillation_hotspots.len(),
        rule_file_audits.len()
    );
    Ok(HygieneReport {
        commits_scanned,
        hygiene_score,
        oscillation_hotspots,
        rule_file_audits,
        proof_digest_blake3: blake3::hash(digest_input.as_bytes()).to_hex().to_string(),
    })
}

pub fn render_hygiene_markdown(report: &HygieneReport) -> String {
    let badge = if report.hygiene_score >= 85 {
        "🟢 **HEALTHY**"
    } else if report.hygiene_score >= 60 {
        "🟡 **DRIFT DETECTED**"
    } else {
        "🔴 **HYGIENE ATTENTION NEEDED**"
    };
    let mut md = format!(
        "<!-- vestige-hygiene -->\n## 🧹 Vestige Weekly Memory Hygiene & RETRACE Oscillation Report\n\n\
         **Score:** **{}/100** ({badge}) · Scanned **{}** commits · Digest `{}`\n\n",
        report.hygiene_score,
        report.commits_scanned,
        prefix(&report.proof_digest_blake3, 24)
    );

    if !report.rule_file_audits.is_empty() {
        md.push_str("### 📄 Agent Rule-File Rot & Context-Bloat Audit\n\n| Rule File | Authored Lines | Status | Dead File References |\n| :--- | :--- | :--- | :--- |\n");
        for r in &report.rule_file_audits {
            let dead: Vec<&str> = r
                .get("dead_file_refs")
                .and_then(Value::as_array)
                .map_or_default(|a| a.iter().filter_map(Value::as_str).collect());
            let dead_str = if dead.is_empty() {
                "none".to_string()
            } else {
                dead.iter()
                    .map(|d| format!("`{d}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let _ = writeln!(
                md,
                "| `{}` | {} | `{}` | {} |",
                jstr(r, "file", "?"),
                ju64(r, "authored_lines", 0),
                jstr(r, "status", "?"),
                dead_str
            );
        }
        md.push('\n');
    }
    if !report.oscillation_hotspots.is_empty() {
        md.push_str("### 🔁 RETRACE Oscillation & Churn Hotspots\n\n| File | Reverts | Fix Commits | Total Touches | Risk |\n| :--- | :--- | :--- | :--- | :--- |\n");
        for h in &report.oscillation_hotspots {
            let _ = writeln!(
                md,
                "| `{}` | **{}** | {} | {} | `{}` |",
                jstr(h, "file", "?"),
                ju64(h, "reverts", 0),
                ju64(h, "fixes", 0),
                ju64(h, "total_touches", 0),
                ju64(h, "oscillation_risk", 0),
            );
        }
        md.push('\n');
    }
    md.push_str("---\n*Generated offline by **Vestige Memory Hygiene Bot** — zero LLMs, zero vectors, \\$0.00.*\n");
    md
}
