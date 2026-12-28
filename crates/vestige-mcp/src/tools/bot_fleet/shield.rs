use super::*;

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
