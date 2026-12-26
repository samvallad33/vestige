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
        if !self.commands.iter().any(|c| c == command) {
            self.commands.push(command.to_string());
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
        self.commands.iter().any(|c| c == command)
    }

    /// How often the failure came back, when running `command` would only repeat it.
    pub(super) fn blocks(&self, command: &str) -> Option<u32> {
        (self.is_locked() && self.commands.iter().any(|c| is_rerun(c, command)))
            .then_some(self.count)
    }
}

/// True for the same command, also with a pipe, a redirect or an output flag added or removed.
/// `cargo test parser` is not a rerun of `cargo test`: narrowing a failure down is progress.
fn is_rerun(failed: &str, command: &str) -> bool {
    let (short, long) = if failed.len() <= command.len() {
        (failed, command)
    } else {
        (command, failed)
    };
    let Some(rest) = long.strip_prefix(short) else {
        return false;
    };
    if !rest.is_empty() && !rest.starts_with([' ', ';', '|', '&', '>']) {
        return false;
    }
    for word in rest.split_whitespace() {
        if word.starts_with(['|', '>', '&', ';']) || word.starts_with("2>") {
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
    telling.sort_unstable();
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

/// A pipe or a second command can end in exit 0 after failed tests (`cargo test | tail`). True when
/// such a run's own summary counts a failed test.
pub(super) fn hides_failed_tests(command: &str, output: &str) -> bool {
    command.contains(['|', ';'])
        && output.lines().any(|line| {
            let words: Vec<&str> = line.split_whitespace().collect();
            line.trim_start().starts_with("test result: FAILED")
                || line.trim_start().starts_with("--- FAIL:")
                || words.windows(2).any(|pair| {
                    matches!(pair, [count, label]
                        if (label.starts_with("failed") || label.starts_with("failing"))
                            && count.parse::<u32>().is_ok_and(|n| n > 0))
                })
        })
}
