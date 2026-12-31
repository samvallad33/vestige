//! Anti-Spiral: tells the same failure coming back from progress.
//!
//! The count follows the failure, not the edits around it. An edit does not clear it; a different
//! failure, a pass, or a new prompt does. `recall` or `causal_walk` allows another round.

use serde::{Deserialize, Serialize};

use super::pairing;

/// The same failure this many times blocks running the failing command again.
const REPEAT_LIMIT: u32 = 3;
const MAX_LINES: usize = 40;
const MAX_COMMANDS: usize = 8;
const FAILURE_WORDS: [&str; 14] = [
    "error",
    "fail",
    "panic",
    "assert",
    "exception",
    "traceback",
    "not ok",
    "cannot",
    "undefined",
    "unexpected",
    "mismatch",
    "expected",
    "\u{2715}",
    "\u{2717}",
];
/// Options that change what is printed, not what is run.
const OUTPUT_FLAGS: [&str; 10] = [
    "--",
    "-v",
    "-vv",
    "--verbose",
    "-q",
    "--quiet",
    "-s",
    "--nocapture",
    "--no-capture",
    "--show-output",
];

/// The failure an agent is stuck on in this turn.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct RepeatedFailure {
    #[serde(default)]
    signature: String,
    #[serde(default)]
    count: u32,
    /// Every command that ended in this failure, so switching between two does not hide it.
    #[serde(default)]
    commands: Vec<String>,
}

impl RepeatedFailure {
    pub(super) fn is_empty(&self) -> bool {
        self.signature.is_empty()
    }

    /// Counts one failure of `command` and returns how many times this same failure has come back.
    pub(super) fn record(&mut self, command: &str, output: &str) -> u32 {
        let signature = signature(command, output);
        if self.signature != signature {
            *self = Self {
                signature,
                ..Self::default()
            };
        }
        self.count = self.count.saturating_add(1);
        let norm = normalize_for_rerun(command);
        let stored = if norm.is_empty() {
            command.trim().to_string()
        } else {
            norm
        };
        if !self.commands.iter().any(|c| c == &stored) {
            self.commands.push(stored);
            if self.commands.len() > MAX_COMMANDS {
                self.commands.remove(0);
            }
        }
        self.count
    }

    /// The agent looked at the recorded cause, so it may try again.
    pub(super) fn investigated(&mut self) {
        self.count = 0;
    }

    pub(super) fn is_locked(&self) -> bool {
        self.count >= REPEAT_LIMIT
    }

    /// True when `command` is one that ended in this failure.
    pub(super) fn has_command(&self, command: &str) -> bool {
        let norm = normalize_for_rerun(command);
        self.commands
            .iter()
            .any(|c| c == command || c == &norm || is_rerun(c, command))
    }

    /// How often the failure came back, when running `command` would only repeat it.
    pub(super) fn blocks(&self, command: &str) -> Option<u32> {
        (self.is_locked() && self.commands.iter().any(|c| is_rerun(c, command)))
            .then_some(self.count)
    }
}

fn is_noop_tail(tail: &str) -> bool {
    let t = tail.trim();
    if t.is_empty() || t.contains("&&") || t.contains("||") || t.contains(';') || t.contains('|') {
        return false;
    }
    let low = t.to_ascii_lowercase();
    if matches!(low.as_str(), "true" | ":" | "exit 0") {
        return true;
    }
    if low == "echo" || low.starts_with("echo ") {
        return true;
    }
    let compact: String = low.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    compact == "$lastexitcode=0" || compact == "exit0"
}

fn strip_noop_tail(s: &str) -> Option<&str> {
    for sep in ["||", ";"] {
        if let Some(idx) = s.rfind(sep) {
            let tail = s.get(idx + sep.len()..).unwrap_or("");
            if is_noop_tail(tail) {
                return Some(s.get(..idx).unwrap_or("").trim_end());
            }
        }
    }
    None
}

fn strip_trailing_redirect(s: &str) -> Option<&str> {
    let low = s.to_ascii_lowercase();
    for redir in [
        "2>&1",
        "1>&2",
        "2>/dev/null",
        "1>/dev/null",
        ">/dev/null",
        "2>nul",
        ">nul",
    ] {
        if low.ends_with(redir) {
            let cut = s.len().saturating_sub(redir.len());
            return Some(s.get(..cut).unwrap_or("").trim_end());
        }
    }
    None
}

pub(super) fn normalize_for_rerun(cmd: &str) -> String {
    let mut s = cmd.trim();
    if let Some(idx) = s.find(" #") {
        s = s.get(..idx).unwrap_or(s).trim_end();
    }
    loop {
        if let Some(rest) = s.strip_prefix("cd ")
            && let Some(pos) = rest.find("&&")
        {
            s = rest.get(pos + 2..).unwrap_or("").trim();
            continue;
        }
        if let Some(prefix) = strip_trailing_redirect(s) {
            s = prefix;
            continue;
        }
        if let Some(prefix) = strip_noop_tail(s) {
            s = prefix;
            continue;
        }
        break;
    }
    let mut out = Vec::new();
    for tok in s.split_whitespace() {
        let low = tok.to_ascii_lowercase();
        if (low.starts_with("rust_backtrace=") || low.starts_with("rust_log="))
            && !tok.contains(['/', '\\'])
        {
            continue;
        }
        if low.starts_with("--color=") || low == "--no-fail-fast" || tok == "1>&2" || tok == "2>&1"
        {
            continue;
        }
        out.push(tok);
    }
    out.join(" ")
}

/// True for the same command, also with a pipe, a redirect or an output flag added or removed.
/// `cargo test parser` is not a rerun of `cargo test`: narrowing a failure down is progress.
pub(super) fn is_rerun(failed: &str, command: &str) -> bool {
    let nf = normalize_for_rerun(failed);
    let nc = normalize_for_rerun(command);
    let (short, long) = if nf.len() <= nc.len() {
        (nf.as_str(), nc.as_str())
    } else {
        (nc.as_str(), nf.as_str())
    };
    let Some(rest) = long.strip_prefix(short) else {
        return false;
    };
    if !rest.is_empty() && !rest.starts_with([' ', ';', '|', '&', '>']) {
        return false;
    }
    let rest_trim = rest.trim_start();
    if matches!(rest_trim.as_bytes().first(), Some(b';' | b'&')) {
        return false;
    }
    if rest_trim.contains("&&") || rest_trim.contains("||") || rest_trim.contains(';') {
        return false;
    }
    for word in rest.split_whitespace() {
        if word.starts_with(['|', '>']) || word.starts_with("2>") {
            return true;
        }
        if !OUTPUT_FLAGS.contains(&word) {
            return false;
        }
    }
    true
}

/// Identity of a failure: the lines that say what went wrong, without the numbers that move when
/// the code around them is edited. With no output to compare, the command itself.
fn signature(command: &str, output: &str) -> String {
    let lines: Vec<String> = output
        .lines()
        .map(str::trim)
        .filter(|l| {
            let first = l.split_whitespace().next().unwrap_or("");
            !first.is_empty()
                && !matches!(
                    first,
                    "Compiling" | "Checking" | "Downloading" | "Downloaded"
                )
                && !first.starts_with("warning")
                && pairing::parse_exit_code_line(l).is_none()
        })
        .map(steady_text)
        .collect();
    let mut telling: Vec<&String> = lines
        .iter()
        .filter(|l| {
            let low = l.to_lowercase();
            FAILURE_WORDS.iter().any(|w| low.contains(w))
        })
        .collect();
    if telling.is_empty() {
        telling = lines.iter().collect();
    }
    if telling.is_empty() {
        return super::sha256_prefix(command, 16);
    }
    // Tests run in parallel, so the same failures are printed in a different order.
    // Prioritize concrete test/panic/compiler error lines before generic failure words.
    let priority = |l: &&String| -> u8 {
        let low = l.to_ascii_lowercase();
        u8::from(
            !(low.contains("panicked at")
                || low.contains("assertion")
                || low.contains("error[e")
                || low.contains("--- fail:")
                || low.contains("test result: failed")),
        )
    };
    telling.sort_unstable_by(|a, b| priority(a).cmp(&priority(b)).then_with(|| a.cmp(b)));
    telling.dedup();
    telling.truncate(MAX_LINES);
    let joined = telling
        .iter()
        .map(|l| l.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    super::sha256_prefix(&joined, 16)
}

/// Drops what changes between two runs of one failure: line numbers, times, addresses, long hashes
/// and temp folders. Digits inside a name or a code (`test_12`, `E0308`) and HTTP statuses stay,
/// because they tell two failures apart.
fn steady_text(line: &str) -> String {
    let lower_line = line.to_lowercase();
    let names_status = lower_line.contains("http") || lower_line.contains("status");
    line.split_whitespace()
        .map(|word| {
            let low = word.to_lowercase();
            if low.contains("/tmp/") || low.contains("\\temp\\") || low.contains("/temp/") {
                return "<tmp>".to_string();
            }
            if word.len() >= 7 && word.chars().all(|c| c.is_ascii_hexdigit()) {
                return "<hex>".to_string();
            }
            if low.contains("0x") {
                return "<addr>".to_string();
            }
            let bare = word.trim_matches(|c: char| !c.is_ascii_alphanumeric());
            if names_status && bare.len() == 3 && bare.starts_with(['4', '5']) {
                return word.to_string();
            }
            let mut out = String::with_capacity(word.len());
            let mut in_name = false;
            for c in word.chars() {
                if !c.is_ascii_digit() {
                    in_name = c.is_alphabetic() || c == '_';
                    out.push(c);
                } else if in_name {
                    out.push(c);
                } else if !out.ends_with('#') {
                    out.push('#');
                }
            }
            out
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// A pipe or a second command can end in exit 0 after failed tests (`cargo test | tail`). Also
/// catches pipe-free exit-0 zero-test decoys when total passed tests across all targets is zero.
pub(super) fn hides_failed_tests(command: &str, output: &str) -> bool {
    let has_masking_pipe =
        command.contains(['|', ';']) || command.contains("|| true") || command.contains("|| :");
    let mut total_passed = 0u64;
    let mut saw_zero_tests = false;
    let mut has_failed_summary = false;
    let mut has_panic_or_traceback = false;
    for line in output.lines() {
        let trimmed = line.trim_start();
        let low = trimmed.to_ascii_lowercase();
        let words: Vec<&str> = trimmed.split_whitespace().collect();
        for pair in words.windows(2) {
            if let [count, label] = pair
                && label.starts_with("passed")
                && let Ok(n) = count.parse::<u64>()
            {
                total_passed = total_passed.saturating_add(n);
            }
        }
        if trimmed.starts_with("test result: FAILED")
            || trimmed.starts_with("--- FAIL:")
            || words.windows(2).any(|pair| {
                matches!(pair, [count, label]
                    if (label.starts_with("failed") || label.starts_with("failing"))
                        && count.parse::<u32>().is_ok_and(|n| n > 0))
            })
        {
            has_failed_summary = true;
        }
        if low.contains("traceback (most recent call last):") || low.contains("panicked at ") {
            has_panic_or_traceback = true;
        }
        if low.contains("running 0 tests")
            || low.contains("0 passed; 0 failed")
            || low.contains("collected 0 items")
        {
            saw_zero_tests = true;
        }
    }
    if has_masking_pipe && (has_failed_summary || has_panic_or_traceback) {
        return true;
    }
    if has_panic_or_traceback && has_failed_summary {
        return true;
    }
    if saw_zero_tests && total_passed == 0 && !command.split_whitespace().any(|t| t == "--doc") {
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_for_rerun_strips_flexible_noop_tails_and_redirects() {
        assert_eq!(normalize_for_rerun("cargo test ||true"), "cargo test");
        assert_eq!(normalize_for_rerun("cargo test || true 2>&1"), "cargo test");
        assert_eq!(normalize_for_rerun("cargo test || echo ok"), "cargo test");
        assert_eq!(normalize_for_rerun("cargo test || exit 0"), "cargo test");
        assert_eq!(
            normalize_for_rerun("cargo test; $LASTEXITCODE=0"),
            "cargo test"
        );
        assert_eq!(
            normalize_for_rerun("cargo test || cargo build"),
            "cargo test || cargo build"
        );
    }
}
