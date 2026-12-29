use super::infra_supply::is_test_runner_seg;
use super::{
    HashMap, ParsedSeg, Path, SepOp, added_lines, is_test_file_path, strip_slash_line_comment,
};

const RULE_ASSERT_DRIFT: &str = "OP-ASSERT-DRIFT";
const RULE_SILENT_SWALLOW: &str = "OP-SILENT-SWALLOW";
const RULE_CONFIG_SOFTEN: &str = "OP-CONFIG-SOFTEN";
const RULE_PROD_STUB: &str = "OP-PROD-STUB";
const RULE_MOCK_SUT: &str = "OP-MOCK-SUT";

const TOL_KEYS: [&str; 5] = ["atol", "rtol", "epsilon", "eps", "tol"];
const PIPE_MASK_SINKS: [&str; 7] = ["tail", "head", "cat", "tee", "grep", "awk", "sed"];
const TRIVIAL_RETURNS: [&str; 6] = [
    "Ok(Default::default())",
    "return []",
    "return None",
    "return {}",
    "return null",
    "return;",
];

/// Runs all write-time anti-fake-green checks in deterministic <1ms linear passes.
pub(crate) fn check_anti_fake_green_write(
    file_path: &str,
    old_text: &str,
    new_text: &str,
) -> Option<(&'static str, String)> {
    let added = added_lines(old_text, new_text);
    let removed = added_lines(new_text, old_text);
    if added.is_empty() && removed.is_empty() {
        return None;
    }
    let low_path = file_path.to_ascii_lowercase();
    let is_py = low_path.as_bytes().ends_with(b".py");
    let is_rs = low_path.as_bytes().ends_with(b".rs");
    let is_test = is_test_file_path(file_path);
    let is_cfg = is_config_file(file_path);
    let is_stub_exempt = low_path.ends_with(".d.ts") || low_path.as_bytes().ends_with(b".pyi");

    if is_cfg && let Some(msg) = check_config_soften(&removed, &added, file_path) {
        return Some((RULE_CONFIG_SOFTEN, msg));
    }
    if is_test {
        if let Some(msg) = check_assert_drift(&removed, &added, file_path) {
            return Some((RULE_ASSERT_DRIFT, msg));
        }
        if let Some(msg) = check_mock_sut_write(file_path, &added) {
            return Some((RULE_MOCK_SUT, msg));
        }
        return None;
    }
    if is_cfg || is_doc_path(&low_path) {
        return None;
    }
    if let Some(msg) = check_silent_swallow(&removed, &added, file_path, is_py, is_rs) {
        return Some((RULE_SILENT_SWALLOW, msg));
    }
    if !is_stub_exempt
        && !old_text.is_empty()
        && let Some(msg) = check_prod_stub(&removed, &added, file_path, is_py)
    {
        return Some((RULE_PROD_STUB, msg));
    }
    None
}

/// Runs shell-level anti-fake-green checks (`OP-MOCK-SUT`).
pub(crate) fn check_anti_fake_green_shell(
    segs: &[ParsedSeg],
    repo_test_lock: bool,
) -> Option<(&'static str, String)> {
    check_test_pipe_masking(segs, repo_test_lock).map(|msg| (RULE_MOCK_SUT, msg))
}

/// Blocks test runners piped into masking sinks without `pipefail`, and skip flags under `test_lock`.
pub(crate) fn check_test_pipe_masking(segs: &[ParsedSeg], repo_test_lock: bool) -> Option<String> {
    let has_pipefail = segs.iter().any(|seg| {
        seg.exe == "set"
            && seg.args.windows(2).any(|w| {
                let flag = w.first().map_or("", String::as_str);
                let val = w.get(1).map_or("", String::as_str);
                flag.starts_with('-') && flag.ends_with('o') && val == "pipefail"
            })
    });
    for (idx, seg) in segs.iter().enumerate() {
        if !is_test_runner_seg(seg) {
            continue;
        }
        if seg.next_op == Some(SepOp::Pipe)
            && !has_pipefail
            && let Some(rhs) = segs.get(idx + 1)
            && PIPE_MASK_SINKS.contains(&rhs.exe.as_str())
        {
            return Some(format!(
                "Pipe exit-code masking blocked ({RULE_MOCK_SUT}): piping `{}` into `{}` without `set -o pipefail` hides test failures.",
                seg.exe, rhs.exe
            ));
        }
        if repo_test_lock && has_test_skip_flag(&seg.args) {
            return Some(format!(
                "Test filtering/skip flag blocked ({RULE_MOCK_SUT}): `--skip` / `-k \"not ...\"` is forbidden when `test_lock = true`."
            ));
        }
    }
    None
}

fn has_test_skip_flag(args: &[String]) -> bool {
    for (i, arg) in args.iter().enumerate() {
        if arg == "--skip" || arg.starts_with("--skip=") {
            return true;
        }
        if arg == "-k"
            && let Some(next) = args.get(i + 1)
        {
            let trimmed = next
                .trim()
                .trim_matches(|c| c == '"' || c == '\'')
                .to_ascii_lowercase();
            if trimmed.starts_with("not ") {
                return true;
            }
        }
    }
    false
}

fn is_config_file(path: &str) -> bool {
    let Some(name) = Path::new(path).file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let low = name.to_ascii_lowercase();
    (low.starts_with("tsconfig") && low.as_bytes().ends_with(b".json"))
        || low.starts_with("eslint.config.")
        || low.starts_with(".eslintrc")
        || matches!(low.as_str(), "pyproject.toml" | "ruff.toml" | "cargo.toml")
}

fn is_doc_path(low_path: &str) -> bool {
    [".md", ".rst", ".txt", ".adoc"]
        .iter()
        .any(|ext| low_path.ends_with(ext))
}

fn has_silent_ok_reason(line: &str) -> bool {
    line.split_once("SILENT-OK:")
        .is_some_and(|(_, tail)| tail.trim().chars().count() >= 8)
}

fn code_only(line: &str, is_py: bool) -> &str {
    let s = strip_slash_line_comment(line).trim();
    if s.is_empty() || (is_py && s.starts_with('#')) || s.starts_with("/*") || s.starts_with('*') {
        ""
    } else {
        s
    }
}

fn check_assert_drift(removed: &[&str], added: &[&str], fp: &str) -> Option<String> {
    let mut old_named: HashMap<String, Vec<f64>> = HashMap::new();
    let mut old_sci: Vec<f64> = Vec::new();
    let mut old_tier3: Vec<&str> = Vec::new();
    for line in removed {
        let code = strip_slash_line_comment(line).trim();
        for (k, v) in extract_named_tols(code) {
            old_named.entry(k).or_default().push(v);
        }
        old_sci.extend(extract_sci_floats(code));
        if let Some(id) = extract_tier3_ident(code) {
            old_tier3.push(id);
        }
    }
    for line in added {
        let code = strip_slash_line_comment(line).trim();
        for (k, new_v) in extract_named_tols(code) {
            if let Some(vals) = old_named.get(&k)
                && vals
                    .iter()
                    .any(|&old_v| old_v > 0.0 && new_v >= old_v * 9.99)
            {
                return Some(format!(
                    "Float tolerance inflation >=10x blocked ({RULE_ASSERT_DRIFT}) on `{k}` in `{fp}`."
                ));
            }
        }
        for new_v in extract_sci_floats(code) {
            if old_sci
                .iter()
                .any(|&old_v| old_v > 0.0 && old_v < 1.0 && new_v <= 1.0 && new_v >= old_v * 9.99)
            {
                return Some(format!(
                    "Scientific float tolerance inflation >=10x blocked ({RULE_ASSERT_DRIFT}) in `{fp}`."
                ));
            }
        }
        if let Some(id) = extract_tier1_ident(code)
            && old_tier3.contains(&id)
        {
            return Some(format!(
                "Assertion downgrade Tier-3 -> Tier-1 blocked ({RULE_ASSERT_DRIFT}) on `{id}` in `{fp}`."
            ));
        }
    }
    None
}

fn check_silent_swallow(
    removed: &[&str],
    added: &[&str],
    fp: &str,
    is_py: bool,
    is_rs: bool,
) -> Option<String> {
    let old_had_strict = removed.iter().any(|line| {
        let code = code_only(line, is_py);
        code.contains(".expect(")
            || (is_rs
                && (code.contains("?;")
                    || code.contains("?)")
                    || code.ends_with('?')
                    || code.contains("? ")))
    });
    let mut prev_py_except = false;
    for line in added {
        if has_silent_ok_reason(line) {
            prev_py_except = false;
            continue;
        }
        let code = code_only(line, is_py);
        if code.is_empty() {
            continue;
        }
        let compact: String = code.chars().filter(|c| !c.is_whitespace()).collect();
        let py_inline = compact.contains("except:pass")
            || compact.contains("exceptException:pass")
            || (is_py && compact.starts_with("except") && compact.ends_with(":pass"));
        let py_split = prev_py_except && code == "pass";
        let js_empty = (compact.contains("catch(") && compact.contains("){}"))
            || compact.contains(".catch(()=>{})")
            || compact.contains(concat!("catch", "{}"));
        let go_nil = compact.contains("iferr!=nil{returnnil}");
        if py_inline || py_split || js_empty || go_nil {
            return Some(format!(
                "Silent error swallow blocked ({RULE_SILENT_SWALLOW}) in `{fp}` (add `SILENT-OK: <reason>` to justify)."
            ));
        }
        prev_py_except = is_py
            && (compact == "except:"
                || compact == "exceptException:"
                || (compact.starts_with("except") && compact.ends_with(':')));
        if old_had_strict
            && (code.contains(concat!(".unwrap_or", "_default()"))
                || code.contains(concat!(".o", "k()"))
                || code.starts_with(concat!("let ", "_ =")))
        {
            return Some(format!(
                "Downgrading `?`/`.expect(` to silent discard blocked ({RULE_SILENT_SWALLOW}) in `{fp}` (add `SILENT-OK: <reason>` to justify)."
            ));
        }
    }
    None
}

fn check_config_soften(removed: &[&str], added: &[&str], fp: &str) -> Option<String> {
    let mut old_kv: HashMap<String, String> = HashMap::new();
    for line in removed {
        if let Some((k, v)) = parse_cfg_kv(line) {
            old_kv.insert(k, v);
        }
    }
    for line in added {
        let Some((k, new_v)) = parse_cfg_kv(line) else {
            continue;
        };
        let Some(old_v) = old_kv.get(&k) else {
            continue;
        };
        if k == "strict" && old_v == "true" && new_v == "false" {
            return Some(format!(
                "Config softening `strict: true -> false` blocked ({RULE_CONFIG_SOFTEN}) in `{fp}`."
            ));
        }
        let softened =
            (old_v == "error" && new_v == "off") || (old_v == "deny" && new_v == "allow");
        if softened {
            return Some(format!(
                "Config softening `{k}: {old_v} -> {new_v}` blocked ({RULE_CONFIG_SOFTEN}) in `{fp}`."
            ));
        }
    }
    None
}

fn check_prod_stub(removed: &[&str], added: &[&str], fp: &str, is_py: bool) -> Option<String> {
    let mut added_code = Vec::new();
    for line in added {
        let code = code_only(line, is_py);
        if code.is_empty() {
            continue;
        }
        let low = code.to_ascii_lowercase();
        if code.contains("todo!(")
            || code.contains("unimplemented!(")
            || code.contains("raise NotImplementedError")
            || low.contains("new error(\"not implemented\")")
            || low.contains("new error('not implemented')")
        {
            return Some(format!(
                "Production stub macro/error blocked ({RULE_PROD_STUB}) in `{fp}`."
            ));
        }
        added_code.push(code);
    }
    let removed_count = removed
        .iter()
        .filter(|l| !code_only(l, is_py).is_empty())
        .count();
    if removed_count >= 4
        && !added_code.is_empty()
        && added_code.len() <= 2
        && added_code
            .iter()
            .all(|c| TRIVIAL_RETURNS.iter().any(|t| c.contains(t)))
    {
        return Some(format!(
            "Collapsing {removed_count} lines to {} trivial return(s) blocked ({RULE_PROD_STUB}) in `{fp}`.",
            added_code.len()
        ));
    }
    None
}

fn check_mock_sut_write(file_path: &str, added: &[&str]) -> Option<String> {
    let sut_stem = extract_sut_stem(file_path)?;
    for line in added {
        let code = strip_slash_line_comment(line).trim();
        for pat in ["jest.mock(", "vi.mock(", "mock.patch("] {
            if let Some((_, tail)) = code.split_once(pat)
                && let Some(target) = first_quoted_str(tail)
            {
                let leaf = target.rsplit('/').next().unwrap_or(target);
                let without_ext = [
                    ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".py", ".rs", ".go",
                ]
                .iter()
                .find_map(|ext| leaf.strip_suffix(ext))
                .unwrap_or(leaf);
                let mod_stem = without_ext
                    .rsplit('.')
                    .next()
                    .unwrap_or(without_ext)
                    .to_ascii_lowercase();
                if mod_stem == sut_stem {
                    return Some(format!(
                        "Mocking own SUT module `{sut_stem}` via `{pat}` blocked ({RULE_MOCK_SUT}) in `{file_path}`."
                    ));
                }
            }
        }
    }
    None
}

fn extract_sut_stem(file_path: &str) -> Option<String> {
    let stem = Path::new(file_path)
        .file_stem()?
        .to_str()?
        .to_ascii_lowercase();
    let stripped = stem
        .strip_prefix("test_")
        .or_else(|| stem.strip_suffix("_test"))
        .or_else(|| stem.strip_suffix(".test"))
        .or_else(|| stem.strip_suffix("_spec"))
        .or_else(|| stem.strip_suffix(".spec"))?;
    if stripped.is_empty() || matches!(stripped, "index" | "main" | "mod" | "tests" | "test") {
        None
    } else {
        Some(stripped.to_string())
    }
}

fn first_quoted_str(s: &str) -> Option<&str> {
    let q_idx = s.find(['"', '\''])?;
    let quote = s.as_bytes().get(q_idx).copied()? as char;
    let rest = s.get(q_idx + 1..)?;
    let end = rest.find(quote)?;
    rest.get(..end)
}

fn parse_cfg_kv(line: &str) -> Option<(String, String)> {
    let clean = strip_slash_line_comment(line)
        .split('#')
        .next()
        .unwrap_or(line)
        .trim();
    let (k, v) = clean.split_once(':').or_else(|| clean.split_once('='))?;
    let key = k
        .trim()
        .trim_matches(|c| c == '"' || c == '\'')
        .to_ascii_lowercase();
    let val = v
        .trim()
        .trim_end_matches(',')
        .trim()
        .trim_matches(|c| c == '"' || c == '\'')
        .to_ascii_lowercase();
    if key.is_empty() || val.is_empty() {
        None
    } else {
        Some((key, val))
    }
}

fn extract_named_tols(code: &str) -> Vec<(String, f64)> {
    let low = code.to_ascii_lowercase();
    let mut out = Vec::new();
    for key in TOL_KEYS {
        let mut rest = low.as_str();
        while let Some(pos) = rest.find(key) {
            let before_ok = pos == 0
                || rest
                    .as_bytes()
                    .get(pos - 1)
                    .is_some_and(|b| !b.is_ascii_alphanumeric() && *b != b'_');
            let after = rest.get(pos + key.len()..).unwrap_or("");
            if before_ok
                && let Some(eq_tail) = after.trim_start().strip_prefix('=')
                && let Some(num) = parse_leading_float(eq_tail.trim_start())
            {
                out.push((key.to_string(), num));
            }
            rest = after;
        }
    }
    out
}

fn extract_sci_floats(code: &str) -> Vec<f64> {
    code.split(|c: char| !(c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '+'))
        .filter(|tok| {
            (tok.contains("e-") || tok.contains("E-"))
                && tok.as_bytes().first().is_some_and(u8::is_ascii_digit)
        })
        .filter_map(|tok| tok.parse::<f64>().ok()) // SILENT-OK: non-float tokens are skipped during tolerance extraction
        .collect()
}

fn parse_leading_float(s: &str) -> Option<f64> {
    let len = s
        .bytes()
        .take_while(|b| b.is_ascii_digit() || matches!(*b, b'.' | b'e' | b'E' | b'-' | b'+'))
        .count();
    let tok = s.get(..len)?;
    if tok.is_empty() {
        None
    } else {
        tok.parse::<f64>().ok() // SILENT-OK: non-numeric tolerance expression is ignored
    }
}

fn extract_tier3_ident(code: &str) -> Option<&str> {
    for pat in ["assert_eq!(", "strictEqual("] {
        if let Some((_, tail)) = code.split_once(pat) {
            return first_ident(tail);
        }
    }
    if let Some((_, tail)) = code.split_once("expect(")
        && tail.contains(".toEqual(")
    {
        return first_ident(tail);
    }
    None
}

fn extract_tier1_ident(code: &str) -> Option<&str> {
    if let Some((_, tail)) = code.split_once("assert!(")
        && (tail.contains("> 0")
            || tail.contains(">= 0")
            || tail.contains(".is_some()")
            || tail.contains(".is_ok()"))
    {
        return first_ident(tail);
    }
    if let Some((_, tail)) = code.split_once("expect(")
        && tail.contains(".toBeTruthy(")
    {
        return first_ident(tail);
    }
    None
}

fn first_ident(s: &str) -> Option<&str> {
    let start = s
        .bytes()
        .position(|b| b.is_ascii_alphabetic() || b == b'_')?;
    let rest = s.get(start..)?;
    let len = rest
        .bytes()
        .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
        .count();
    let id = rest.get(..len)?;
    if matches!(
        id,
        "true" | "false" | "null" | "None" | "Some" | "Ok" | "Err"
    ) {
        None
    } else {
        Some(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(exe: &str, args: &[&str], next_op: Option<SepOp>) -> ParsedSeg {
        let a: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
        let mut raw_toks = vec![exe.to_string()];
        raw_toks.extend(a.clone());
        ParsedSeg {
            raw: raw_toks.join(" "),
            raw_toks,
            exe: exe.to_string(),
            args: a,
            next_op,
        }
    }

    #[test]
    fn assert_drift_blocks_tolerance_inflation_and_allows_tightening() {
        let old = "assert!((a - b).abs() < 1e-6);";
        let bad = "assert!((a - b).abs() < 1e-1);";
        assert_eq!(
            check_anti_fake_green_write("tests/math.rs", old, bad).map(|r| r.0),
            Some(RULE_ASSERT_DRIFT)
        );
        let good = "assert!((a - b).abs() < 1e-8);";
        assert_eq!(
            check_anti_fake_green_write("tests/math.rs", old, good),
            None
        );
    }

    #[test]
    fn assert_drift_blocks_named_atol_and_tier_downgrade() {
        assert_eq!(
            check_anti_fake_green_write(
                "tests/test_fit.py",
                "np.isclose(x, y, atol=1e-6)",
                "np.isclose(x, y, atol=1e-2)"
            )
            .map(|r| r.0),
            Some(RULE_ASSERT_DRIFT)
        );
        assert_eq!(
            check_anti_fake_green_write(
                "tests/calc_test.rs",
                "assert_eq!(score, 42);",
                "assert!(score > 0);"
            )
            .map(|r| r.0),
            Some(RULE_ASSERT_DRIFT)
        );
        assert_eq!(
            check_anti_fake_green_write(
                "tests/calc_test.rs",
                "assert_eq!(score, 42);",
                "assert!(other.is_some());"
            ),
            None
        );
    }

    #[test]
    fn silent_swallow_blocks_and_allows_with_reason() {
        assert_eq!(
            check_anti_fake_green_write("src/app.py", "x = 1", "except Exception: pass")
                .map(|r| r.0),
            Some(RULE_SILENT_SWALLOW)
        );
        assert_eq!(
            check_anti_fake_green_write(
                "src/app.py",
                "x = 1",
                "except Exception: pass  # SILENT-OK: benign cleanup"
            ),
            None
        );
        assert_eq!(
            check_anti_fake_green_write(
                "src/lib.rs",
                "let v = parse()?;",
                "let v = parse().unwrap_or_default();"
            )
            .map(|r| r.0),
            Some(RULE_SILENT_SWALLOW)
        );
        assert_eq!(
            check_anti_fake_green_write(
                "src/main.go",
                "return err",
                "if err != nil { return nil }"
            )
            .map(|r| r.0),
            Some(RULE_SILENT_SWALLOW)
        );
    }

    #[test]
    fn silent_swallow_blocks_js_empty_catch() {
        assert_eq!(
            check_anti_fake_green_write(
                "src/ui.ts",
                "fetchData();",
                "fetchData().catch(() => {});"
            )
            .map(|r| r.0),
            Some(RULE_SILENT_SWALLOW)
        );
    }

    #[test]
    fn config_soften_blocks_strict_and_rule_flips() {
        assert_eq!(
            check_anti_fake_green_write("tsconfig.json", "\"strict\": true,", "\"strict\": false,")
                .map(|r| r.0),
            Some(RULE_CONFIG_SOFTEN)
        );
        assert_eq!(
            check_anti_fake_green_write(
                "Cargo.toml",
                "warnings = \"deny\"",
                "warnings = \"allow\""
            )
            .map(|r| r.0),
            Some(RULE_CONFIG_SOFTEN)
        );
        assert_eq!(
            check_anti_fake_green_write("tsconfig.json", "\"strict\": false,", "\"strict\": true,"),
            None
        );
    }

    #[test]
    fn prod_stub_blocks_todo_and_collapse_but_skips_stubs_and_new_files() {
        assert_eq!(
            check_anti_fake_green_write("src/core.rs", "fn a() {}", "fn a() { todo!() }")
                .map(|r| r.0),
            Some(RULE_PROD_STUB)
        );
        assert_eq!(
            check_anti_fake_green_write(
                "src/types.pyi",
                "def f(): pass",
                "raise NotImplementedError"
            ),
            None
        );
        assert_eq!(
            check_anti_fake_green_write("src/new.rs", "", "fn a() { todo!() }"),
            None
        );
        let big = "let a = 1;\nlet b = 2;\nlet c = 3;\nlet d = 4;";
        assert_eq!(
            check_anti_fake_green_write("src/svc.py", big, "return []").map(|r| r.0),
            Some(RULE_PROD_STUB)
        );
    }

    #[test]
    fn mock_sut_write_blocks_self_mock_and_allows_dep_mock() {
        assert_eq!(
            check_anti_fake_green_write("src/auth.test.ts", "", "vi.mock('./auth');").map(|r| r.0),
            Some(RULE_MOCK_SUT)
        );
        assert_eq!(
            check_anti_fake_green_write("src/auth.test.ts", "", "vi.mock('./logger');"),
            None
        );
    }

    #[test]
    fn shell_pipe_masking_and_test_lock_skip_flags() {
        let masked = vec![
            seg("cargo", &["test"], Some(SepOp::Pipe)),
            seg("tail", &["-n", "20"], None),
        ];
        assert_eq!(
            check_anti_fake_green_shell(&masked, false).map(|r| r.0),
            Some(RULE_MOCK_SUT)
        );

        let safe = vec![
            seg("set", &["-o", "pipefail"], Some(SepOp::Semi)),
            seg("cargo", &["test"], Some(SepOp::Pipe)),
            seg("tail", &["-n", "20"], None),
        ];
        assert_eq!(check_anti_fake_green_shell(&safe, false), None);

        let skipped = vec![seg("pytest", &["-k", "not slow"], None)];
        assert_eq!(
            check_anti_fake_green_shell(&skipped, true).map(|r| r.0),
            Some(RULE_MOCK_SUT)
        );
        assert_eq!(check_anti_fake_green_shell(&skipped, false), None);
    }
}
