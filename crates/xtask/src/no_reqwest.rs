//! Fail-closed verification that `reqwest` is absent from every release feature set.
//!
//! Pure-Rust replacement for `scripts/check-release-no-reqwest.py`.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::process::Command;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandOutput {
    pub status: i32,
    pub combined_output: String,
}

/// Extracts every distinct release Cargo feature set from `release-and-publish.yml`.
pub fn release_feature_sets(text: &str) -> Result<Vec<(String, Vec<String>)>, String> {
    let mut joined = Vec::new();
    let mut pending = String::new();
    for raw in text.lines() {
        let trimmed_end = raw.trim_end_matches([' ', '\t', '\r']);
        if let Some(without_slash) = trimmed_end.strip_suffix('\\') {
            pending.push_str(without_slash);
            pending.push(' ');
        } else {
            let mut full = std::mem::take(&mut pending);
            full.push_str(raw.trim_end_matches('\r'));
            joined.push(full);
        }
    }
    if !pending.is_empty() {
        joined.push(pending);
    }

    let mut sets: Vec<(String, Vec<String>)> = Vec::new();
    let mut target = String::new();
    for line in &joined {
        let t = line.trim();
        if let Some(val) = t
            .strip_prefix("target:")
            .or_else(|| t.strip_prefix("- target:"))
        {
            let v = val.trim();
            if !v.is_empty()
                && v.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'-'))
            {
                target = v.to_string();
            }
        }
        if let Some(rest) = t.strip_prefix("cargo_flags:") {
            let quoted = rest.trim();
            if let Some(inner) = quoted.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
                let label = if target.is_empty() {
                    "cargo_flags".to_string()
                } else {
                    target.clone()
                };
                sets.push((label, split_shell_words(inner)));
            }
        }
    }

    for line in &joined {
        if !line.contains("vestige-mcp") || line.contains("matrix.cargo_flags") {
            continue;
        }
        let tokens = split_shell_words(line);
        if !is_cargo_build_line(&tokens) {
            continue;
        }
        let mut args = Vec::new();
        if tokens.iter().any(|t| t == "--no-default-features") {
            args.push("--no-default-features".to_string());
        }
        if let Some(pos) = tokens.iter().position(|t| t == "--features")
            && let Some(feat) = tokens.get(pos + 1)
        {
            args.push("--features".to_string());
            args.push(feat.trim_matches(['"', '\'']).to_string());
        }
        let label = extract_target_label(&tokens, line);
        sets.push((label, args));
    }

    let mut seen = BTreeSet::new();
    let mut unique = Vec::new();
    for (label, args) in sets {
        if seen.insert(args.clone()) {
            unique.push((label, args));
        }
    }
    if unique.is_empty() {
        return Err("no release feature sets found in release-and-publish.yml".to_string());
    }
    Ok(unique)
}

fn is_cargo_build_line(tokens: &[String]) -> bool {
    let Some(cargo_idx) = tokens.iter().position(|t| t == "cargo") else {
        return false;
    };
    let rest = tokens.get(cargo_idx + 1..).unwrap_or(&[]);
    if rest.first().map(String::as_str) == Some("build") {
        return true;
    }
    rest.first().map(String::as_str) == Some("ndk") && rest.iter().any(|t| t == "build")
}

fn extract_target_label(tokens: &[String], line: &str) -> String {
    if let Some(pos) = tokens.iter().position(|t| t == "--target")
        && let Some(raw) = tokens.get(pos + 1)
    {
        let cleaned = raw
            .trim_matches('"')
            .trim_start_matches("${{")
            .trim()
            .trim_end_matches("}}")
            .trim();
        if !cleaned.is_empty() {
            return cleaned.to_string();
        }
    }
    if line.contains("cargo ndk") || line.contains("linux-android") {
        "aarch64-linux-android".to_string()
    } else {
        "vestige-mcp".to_string()
    }
}

fn split_shell_words(input: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    for ch in input.chars() {
        match quote {
            Some(q) if ch == q => quote = None,
            None if ch == '"' || ch == '\'' => quote = Some(ch),
            None if ch.is_ascii_whitespace() => {
                if !current.is_empty() {
                    words.push(std::mem::take(&mut current));
                }
            }
            Some(_) | None => current.push(ch),
        }
    }
    if !current.is_empty() {
        words.push(current);
    }
    words
}

pub fn check_feature_set_with<F>(label: &str, args: &[String], mut run: F) -> Result<(), String>
where
    F: FnMut(&[String]) -> Result<CommandOutput, String>,
{
    let mut cmd = vec![
        "cargo".to_string(),
        "tree".to_string(),
        "-p".to_string(),
        "vestige-mcp".to_string(),
        "--locked".to_string(),
        "-e".to_string(),
        "features".to_string(),
        "-i".to_string(),
        "reqwest".to_string(),
    ];
    cmd.extend(args.iter().cloned());

    let out = run(&cmd)?;
    let has_reqwest_version = has_reqwest_pkg(&out.combined_output);
    if out.status == 0 || has_reqwest_version {
        return Err(format!(
            "FAIL: {label} links reqwest\n{}",
            out.combined_output
        ));
    }
    if !out.combined_output.contains("did not match any packages") {
        return Err(format!(
            "FAIL: cargo tree did not prove reqwest absent for {label} (exit {})\n{}",
            out.status, out.combined_output
        ));
    }
    Ok(())
}

fn has_reqwest_pkg(output: &str) -> bool {
    let mut rest = output;
    while let Some(idx) = rest.find("reqwest v") {
        let after = rest.get(idx + "reqwest v".len()..).unwrap_or("");
        if after.as_bytes().first().is_some_and(u8::is_ascii_digit) {
            return true;
        }
        rest = after;
    }
    false
}

pub fn check_no_reqwest(root: &Path, workflow_path: &Path) -> Result<Vec<String>, String> {
    let text = fs::read_to_string(workflow_path)
        .map_err(|e| format!("failed reading {}: {e}", workflow_path.display()))?;
    let sets = release_feature_sets(&text)?;
    let mut log = Vec::new();

    for (label, args) in &sets {
        let suffix = if args.is_empty() {
            String::new()
        } else {
            format!(" ({})", args.join(" "))
        };
        log.push(format!("== {label}{suffix}"));
        check_feature_set_with(label, args, |cmd| {
            let (program, rest) = cmd
                .split_first()
                .ok_or_else(|| "empty cargo command".to_string())?;
            let out = Command::new(program)
                .args(rest)
                .current_dir(root)
                .env("CARGO_TERM_COLOR", "never")
                .output()
                .map_err(|e| format!("failed spawning {program}: {e}"))?;
            let mut combined = String::from_utf8_lossy(&out.stdout).into_owned();
            combined.push_str(&String::from_utf8_lossy(&out.stderr));
            Ok(CommandOutput {
                status: out.status.code().unwrap_or(1),
                combined_output: combined,
            })
        })?;
        log.push("ok: reqwest absent".to_string());
    }
    Ok(log)
}
