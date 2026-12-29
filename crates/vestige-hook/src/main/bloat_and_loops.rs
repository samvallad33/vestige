use super::{
    HashMap, ParsedSeg, SepOp, added_lines, is_test_file_path, strip_slash_line_comment,
    unwrap_js_package_runner,
};

const HEAVY_CRATES: &[&str] = &[
    "tokio", "tower", "hyper", "axum", "tonic", "gix", "sqlx", "clap", "serde",
];
const SHADOW_DEPS: &[&str] = &[
    "axios",
    "node-fetch",
    "isomorphic-fetch",
    "moment",
    "rimraf",
    "mkdirp",
    "is-odd",
    "is-even",
    "left-pad",
];
const METERED_API_MARKERS: &[&str] = &[
    "openai",
    "anthropic",
    "chat.completions.create",
    "messages.create",
    "responses.create",
    "stripe.",
    "twilio",
    "sendgrid",
    "boto3",
    "elevenlabs",
    "replicate.",
    "api.openai.com",
    "api.anthropic.com",
    "api.stripe.com",
];
const LOOP_CAP_MARKERS: &[&str] = &[
    "max_retries",
    "max_attempts",
    "max_iters",
    "max_iterations",
    "max_pages",
    "max_cost",
    "budget",
    "limit",
    "stop_after_attempt",
    "range(",
    ".take(",
];
const CODE_EXTS: &[&str] = &[".py", ".js", ".ts", ".rs", ".go", ".sh"];
const HANG_TIMEOUT_SECS: f64 = 300.0;

pub(crate) fn check_bloat_and_loops_write(
    file_path: &str,
    old_text: &str,
    new_text: &str,
) -> Option<(&'static str, String)> {
    let norm = file_path.replace('\\', "/");
    let file_name = norm.rsplit('/').next().unwrap_or(norm.as_str());
    if file_name.eq_ignore_ascii_case("Cargo.toml") {
        return check_cargo_toml_bloat(old_text, new_text);
    }
    if file_name.eq_ignore_ascii_case("package.json") {
        return check_package_json_shadow(old_text, new_text);
    }
    let low_name = file_name.to_ascii_lowercase();
    if CODE_EXTS.iter().any(|ext| low_name.ends_with(ext)) && !is_test_file_path(file_path) {
        return check_unbounded_spend_loop(file_name, new_text);
    }
    None
}

pub(crate) fn check_bloat_and_loops_shell(segs: &[ParsedSeg]) -> Option<(&'static str, String)> {
    for seg in segs {
        if let Some(hit) = check_shell_bloat(seg) {
            return Some(hit);
        }
        if seg.next_op == Some(SepOp::Background)
            || matches!(seg.exe.as_str(), "timeout" | "gtimeout")
        {
            continue;
        }
        if let Some(reason) = check_hang_cmd(seg) {
            return Some(("OP-HANG-CMD", reason));
        }
    }
    None
}

fn toml_strip_comment(line: &str) -> &str {
    let (mut in_dq, mut in_sq) = (false, false);
    for (idx, ch) in line.char_indices() {
        match ch {
            '"' if !in_sq => in_dq = !in_dq,
            '\'' if !in_dq => in_sq = !in_sq,
            '#' if !in_dq && !in_sq => return line.get(..idx).unwrap_or(line),
            _ => {}
        }
    }
    line
}

fn cargo_dep_section_crate(header: &str) -> Option<&str> {
    let h = header.trim();
    if matches!(
        h,
        "dependencies" | "dev-dependencies" | "build-dependencies" | "workspace.dependencies"
    ) {
        return Some("");
    }
    for prefix in [
        "dependencies.",
        "dev-dependencies.",
        "build-dependencies.",
        "workspace.dependencies.",
    ] {
        if let Some(rest) = h.strip_prefix(prefix) {
            return Some(rest.trim_matches(['"', '\'']));
        }
    }
    if h.starts_with("target.") {
        for tag in [".dependencies", ".dev-dependencies", ".build-dependencies"] {
            if h.ends_with(tag) {
                return Some("");
            }
            let dot_tag = format!("{tag}.");
            if let Some((_, rest)) = h.split_once(&dot_tag) {
                return Some(rest.trim_matches(['"', '\'']));
            }
        }
    }
    None
}

fn is_wildcard_version(rhs: &str) -> bool {
    let trimmed = rhs.trim();
    if matches!(trimmed, "\"*\"" | "'*'") {
        return true;
    }
    for key in ["version =", "version="] {
        if let Some((_, after)) = trimmed.split_once(key) {
            let val = after.split([',', '}']).next().unwrap_or(after).trim();
            if matches!(val, "\"*\"" | "'*'") {
                return true;
            }
        }
    }
    false
}

fn features_array_has_bomb(rhs: &str) -> Option<&'static str> {
    let pos = rhs.find("features")?;
    let after_key = rhs.get(pos + "features".len()..)?.trim_start();
    let after_eq = after_key.strip_prefix('=')?.trim_start();
    let arr = after_eq.strip_prefix('[')?.split(']').next()?;
    for item in arr.split(',') {
        let clean = item.trim().trim_matches(['"', '\'']);
        if matches!(clean, "full" | "all" | "all-features") {
            return match clean {
                "full" => Some("full"),
                "all" => Some("all"),
                _ => Some("all-features"),
            };
        }
    }
    None
}

fn check_cargo_toml_bloat(old_text: &str, new_text: &str) -> Option<(&'static str, String)> {
    let mut old_counts: HashMap<&str, usize> = HashMap::new();
    for line in old_text.lines() {
        *old_counts.entry(line.trim()).or_insert(0) += 1;
    }
    let mut dep_crate: Option<&str> = None;
    for raw in new_text.lines() {
        let trimmed = raw.trim();
        let is_added = match old_counts.get_mut(trimmed) {
            Some(cnt) if *cnt > 0 => {
                *cnt -= 1;
                false
            }
            _ => true,
        };
        let code = toml_strip_comment(raw).trim();
        if let Some(hdr) = code.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            dep_crate = cargo_dep_section_crate(hdr);
            continue;
        }
        let Some(section_crate) = dep_crate else {
            continue;
        };
        if !is_added || code.is_empty() {
            continue;
        }
        let Some((lhs, rhs)) = code.split_once('=') else {
            continue;
        };
        let key = lhs.trim().trim_matches(['"', '\'']);
        let krate = if section_crate.is_empty() {
            key.split('.').next().unwrap_or(key)
        } else {
            section_crate
        };
        if (section_crate.is_empty() || key == "version") && is_wildcard_version(rhs) {
            return Some((
                "OP-BLOAT-005",
                format!("Wildcard dependency version `*` blocked for `{krate}` in Cargo.toml."),
            ));
        }
        let check_feat = key == "features" || code.contains("features");
        if check_feat
            && HEAVY_CRATES.iter().any(|c| c.eq_ignore_ascii_case(krate))
            && let Some(feat) = features_array_has_bomb(code)
        {
            return Some((
                "OP-BLOAT-005",
                format!(
                    "Feature bomb `{feat}` blocked on heavy crate `{krate}` in Cargo.toml; enable only required features."
                ),
            ));
        }
    }
    None
}

fn check_package_json_shadow(old_text: &str, new_text: &str) -> Option<(&'static str, String)> {
    for line in added_lines(old_text, new_text) {
        let Some((lhs, _)) = line.trim().split_once(':') else {
            continue;
        };
        let pkg = lhs.trim().trim_matches('"').to_ascii_lowercase();
        if SHADOW_DEPS.contains(&pkg.as_str()) {
            let quoted = format!("\"{pkg}\"");
            if !old_text.to_ascii_lowercase().contains(&quoted) {
                return Some((
                    "OP-BLOAT-003",
                    format!(
                        "Shadow dependency `{pkg}` blocked in package.json; use built-in stdlib/Web APIs instead."
                    ),
                ));
            }
        }
    }
    None
}

fn check_shell_bloat(seg: &ParsedSeg) -> Option<(&'static str, String)> {
    let exe = seg.exe.as_str();
    if exe == "cargo" {
        let sub_pos = seg
            .args
            .iter()
            .position(|a| !a.starts_with('-') && !a.starts_with('+'));
        if sub_pos.and_then(|i| seg.args.get(i)).map(String::as_str) == Some("add") {
            let mut i = sub_pos.unwrap_or(0) + 1;
            while let Some(tok) = seg.args.get(i).map(String::as_str) {
                let feats = if tok == "--features" || tok == "-F" {
                    seg.args.get(i + 1).map(String::as_str)
                } else {
                    tok.strip_prefix("--features=")
                        .or_else(|| tok.strip_prefix("-F").filter(|s| !s.is_empty()))
                };
                if let Some(val) = feats
                    && val.split(',').any(|f| f.trim() == "full")
                {
                    return Some((
                        "OP-BLOAT-005",
                        "Feature bomb `--features full` / `-F full` blocked on `cargo add`.".into(),
                    ));
                }
                i += 1;
            }
        }
    }
    if matches!(exe, "npm" | "pnpm" | "yarn" | "bun") {
        let sub_idx = seg.args.iter().position(|a| !a.starts_with('-'))?;
        let sub = seg.args.get(sub_idx)?.as_str();
        if matches!(sub, "add" | "install" | "i") {
            for arg in seg.args.get(sub_idx + 1..).unwrap_or(&[]) {
                if arg.starts_with('-') || arg.starts_with('@') {
                    continue;
                }
                let pkg = arg.split('@').next().unwrap_or(arg).to_ascii_lowercase();
                if SHADOW_DEPS.contains(&pkg.as_str()) {
                    return Some((
                        "OP-BLOAT-003",
                        format!(
                            "Shadow dependency `{pkg}` blocked on `{exe} {sub}`; use built-in stdlib/Web APIs instead."
                        ),
                    ));
                }
            }
        }
    }
    None
}

#[path = "bloat_and_loops/hang_and_spend.rs"]
mod hang_and_spend;
use hang_and_spend::{
    body_has_cap_marker, check_hang_cmd, extract_loop_body, is_unbounded_loop_header,
};

fn check_unbounded_spend_loop(file_name: &str, text: &str) -> Option<(&'static str, String)> {
    let ext = file_name
        .rsplit_once('.')
        .map(|(_, e)| e.to_ascii_lowercase())?;
    let lines: Vec<&str> = text.lines().collect();
    for (idx, raw) in lines.iter().enumerate() {
        let code = if matches!(ext.as_str(), "py" | "sh") {
            raw.split('#').next().unwrap_or(raw).trim()
        } else {
            strip_slash_line_comment(raw).trim()
        };
        if !is_unbounded_loop_header(code, &ext) {
            continue;
        }
        let body_low =
            extract_loop_body(&lines, idx, &ext, strip_slash_line_comment).to_ascii_lowercase();
        let Some(api) = METERED_API_MARKERS.iter().find(|m| body_low.contains(*m)) else {
            continue;
        };
        if !body_has_cap_marker(&body_low) {
            return Some((
                "OP-SPEND-LOOP",
                format!(
                    "Unbounded loop calling metered API `{api}` without a cap marker blocked in `{file_name}`."
                ),
            ));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(exe: &str, args: &[&str], next_op: Option<SepOp>) -> ParsedSeg {
        let mut raw_toks = vec![exe.to_string()];
        raw_toks.extend(args.iter().map(|a| (*a).to_string()));
        ParsedSeg {
            raw: raw_toks.join(" "),
            raw_toks,
            exe: exe.to_string(),
            args: args.iter().map(|a| (*a).to_string()).collect(),
            next_op,
        }
    }

    #[test]
    fn op_bloat_005_blocks_full_feature_and_wildcard() {
        let hit = check_bloat_and_loops_write(
            "Cargo.toml",
            "[dependencies]\n",
            "[dependencies]\ntokio = { version = \"1\", features = [\"full\"] }\n",
        );
        assert_eq!(hit.as_ref().map(|(r, _)| *r), Some("OP-BLOAT-005"));

        let wild = check_bloat_and_loops_write(
            "crates/app/Cargo.toml",
            "[dependencies]\n",
            "[dependencies]\nserde = \"*\"\n",
        );
        assert_eq!(wild.as_ref().map(|(r, _)| *r), Some("OP-BLOAT-005"));

        let sub = check_bloat_and_loops_write(
            "Cargo.toml",
            "[dependencies.sqlx]\nversion = \"0.8\"\n",
            "[dependencies.sqlx]\nversion = \"0.8\"\nfeatures = [\"all\"]\n",
        );
        assert_eq!(sub.as_ref().map(|(r, _)| *r), Some("OP-BLOAT-005"));
    }

    #[test]
    fn op_bloat_005_allows_features_section_and_surgical_deps() {
        let ok = check_bloat_and_loops_write(
            "Cargo.toml",
            "[features]\ndefault = []\n",
            "[features]\ndefault = []\nfull = [\"serde\"]\n[dependencies]\ntokio = { version = \"1\", features = [\"rt\", \"macros\"] }\n",
        );
        assert!(ok.is_none());
    }

    #[test]
    fn op_bloat_005_blocks_cargo_add_full() {
        let hit = check_bloat_and_loops_shell(&[seg(
            "cargo",
            &["add", "tokio", "--features", "full"],
            None,
        )]);
        assert_eq!(hit.as_ref().map(|(r, _)| *r), Some("OP-BLOAT-005"));
        let hit_short =
            check_bloat_and_loops_shell(&[seg("cargo", &["add", "tokio", "-F", "rt,full"], None)]);
        assert_eq!(hit_short.as_ref().map(|(r, _)| *r), Some("OP-BLOAT-005"));
        let ok = check_bloat_and_loops_shell(&[seg(
            "cargo",
            &["add", "tokio", "-F", "rt,macros"],
            None,
        )]);
        assert!(ok.is_none());
    }

    #[test]
    fn op_bloat_003_blocks_shadow_deps_in_package_json_and_shell() {
        let hit = check_bloat_and_loops_write(
            "web/package.json",
            "{\"dependencies\":{}}\n",
            "{\"dependencies\":{\n  \"axios\": \"^1.7.0\"\n}}\n",
        );
        assert_eq!(hit.as_ref().map(|(r, _)| *r), Some("OP-BLOAT-003"));

        let sh = check_bloat_and_loops_shell(&[seg("pnpm", &["add", "moment"], None)]);
        assert_eq!(sh.as_ref().map(|(r, _)| *r), Some("OP-BLOAT-003"));
    }

    #[test]
    fn op_bloat_003_allows_existing_shadow_dep_bump() {
        let ok = check_bloat_and_loops_write(
            "package.json",
            "{\"dependencies\":{\n  \"axios\": \"^1.6.0\"\n}}\n",
            "{\"dependencies\":{\n  \"axios\": \"^1.7.0\"\n}}\n",
        );
        assert!(ok.is_none());
        let ok_sh = check_bloat_and_loops_shell(&[seg("npm", &["install", "zod"], None)]);
        assert!(ok_sh.is_none());
    }

    #[test]
    fn op_spend_loop_blocks_unbounded_openai_python_loop() {
        let py = "while True:\n    resp = client.chat.completions.create(model='gpt-5')\n";
        let hit = check_bloat_and_loops_write("agent.py", "", py);
        assert_eq!(hit.as_ref().map(|(r, _)| *r), Some("OP-SPEND-LOOP"));
    }

    #[test]
    fn op_spend_loop_allows_bounded_while_true_with_max_retries() {
        let py = "while True:\n    resp = client.chat.completions.create(model='gpt-5')\n    if attempts >= max_retries:\n        break\n";
        assert!(check_bloat_and_loops_write("agent.py", "", py).is_none());
    }

    #[test]
    fn op_spend_loop_blocks_js_rust_and_skips_tests() {
        let js = "for (;;) {\n  await fetch('https://api.openai.com/v1/responses');\n}\n";
        assert_eq!(
            check_bloat_and_loops_write("src/worker.ts", "", js).map(|(r, _)| r),
            Some("OP-SPEND-LOOP")
        );
        let rs = "loop {\n    call_anthropic();\n}\n";
        assert_eq!(
            check_bloat_and_loops_write("src/main.rs", "", rs).map(|(r, _)| r),
            Some("OP-SPEND-LOOP")
        );
        assert!(
            check_bloat_and_loops_write(
                "tests/test_agent.py",
                "",
                "while True:\n    openai.chat.completions.create()\n"
            )
            .is_none()
        );
    }

    #[test]
    fn op_hang_cmd_blocks_follow_watch_and_dev_servers() {
        for s in [
            seg("tail", &["-f", "app.log"], None),
            seg("docker", &["logs", "-f", "web"], None),
            seg("kubectl", &["logs", "-f", "pod/api"], None),
            seg("journalctl", &["-f"], None),
            seg("watch", &["ls"], None),
            seg("cargo", &["watch", "-x", "check"], None),
            seg("npm", &["run", "dev"], None),
            seg("vite", &[], None),
            seg("next", &["dev"], None),
        ] {
            assert_eq!(
                check_bloat_and_loops_shell(&[s]).map(|(r, _)| r),
                Some("OP-HANG-CMD")
            );
        }
    }

    #[test]
    fn op_hang_cmd_allows_timeout_background_and_ping_c3() {
        assert!(
            check_bloat_and_loops_shell(&[seg("timeout", &["10", "tail", "-f", "app.log"], None)])
                .is_none()
        );
        assert!(
            check_bloat_and_loops_shell(&[seg(
                "tail",
                &["-f", "app.log"],
                Some(SepOp::Background)
            )])
            .is_none()
        );
        assert!(
            check_bloat_and_loops_shell(&[seg("ping", &["-c", "3", "1.1.1.1"], None)]).is_none()
        );
        assert!(check_bloat_and_loops_shell(&[seg("top", &["-b", "-n", "1"], None)]).is_none());
        assert!(check_bloat_and_loops_shell(&[seg("sleep", &["300"], None)]).is_none());
    }

    #[test]
    fn op_hang_cmd_vitest_jest_tsc_ping_and_sleep() {
        assert!(check_bloat_and_loops_shell(&[seg("vitest", &["run"], None)]).is_none());
        assert_eq!(
            check_bloat_and_loops_shell(&[seg("vitest", &[], None)]).map(|(r, _)| r),
            Some("OP-HANG-CMD")
        );
        assert_eq!(
            check_bloat_and_loops_shell(&[seg("jest", &["--watch"], None)]).map(|(r, _)| r),
            Some("OP-HANG-CMD")
        );
        assert_eq!(
            check_bloat_and_loops_shell(&[seg("tsc", &["-w"], None)]).map(|(r, _)| r),
            Some("OP-HANG-CMD")
        );
        assert_eq!(
            check_bloat_and_loops_shell(&[seg("ping", &["1.1.1.1"], None)]).map(|(r, _)| r),
            Some("OP-HANG-CMD")
        );
        assert_eq!(
            check_bloat_and_loops_shell(&[seg("sleep", &["301"], None)]).map(|(r, _)| r),
            Some("OP-HANG-CMD")
        );
    }

    #[test]
    fn op_hang_cmd_unwraps_npx_package_runner() {
        assert_eq!(
            check_bloat_and_loops_shell(&[seg("npx", &["vitest"], None)]).map(|(r, _)| r),
            Some("OP-HANG-CMD")
        );
        assert!(check_bloat_and_loops_shell(&[seg("npx", &["vitest", "run"], None)]).is_none());
    }
}
