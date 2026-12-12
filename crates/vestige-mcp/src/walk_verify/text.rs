//! Output colors, refusals, paths, and the text helpers that keep Python's
//! meaning of "line", "strip", "[:n]" and "%g".

use std::fmt;
use std::io::{IsTerminal, Write};
use std::path::{Component, Path, PathBuf};

use anyhow::Context;
use chrono::Utc;
use serde_json::Value;

use super::json::canonical_json;

#[derive(Clone, Copy)]
pub(super) struct Palette {
    pub b: &'static str,
    pub d: &'static str,
    pub c: &'static str,
    pub g: &'static str,
    pub r: &'static str,
    pub y: &'static str,
    pub o: &'static str,
}

const COLOR: Palette = Palette {
    b: "\x1b[1m",
    d: "\x1b[2m",
    c: "\x1b[1;36m",
    g: "\x1b[1;32m",
    r: "\x1b[1;31m",
    y: "\x1b[1;33m",
    o: "\x1b[0m",
};

const PLAIN: Palette = Palette {
    b: "",
    d: "",
    c: "",
    g: "",
    r: "",
    y: "",
    o: "",
};

impl Palette {
    /// Color on a terminal or under `FORCE_COLOR`; never under `NO_COLOR`.
    pub fn detect() -> Self {
        let set = |name: &str| std::env::var_os(name).is_some_and(|value| !value.is_empty());
        if set("FORCE_COLOR") {
            COLOR
        } else if set("NO_COLOR") || !std::io::stdout().is_terminal() {
            PLAIN
        } else {
            COLOR
        }
    }

    pub fn verdict(&self, verdict: &str) -> &'static str {
        match verdict {
            "good" => self.g,
            "bad" => self.r,
            _ => self.y,
        }
    }
}

/// A refusal with its own exit code. The message is the whole output.
#[derive(Debug)]
pub(super) struct Stop {
    pub code: i32,
    pub message: String,
}

/// An error that ends the run with `code` after printing `message`.
pub(super) fn stop(code: i32, message: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(Stop {
        code,
        message: message.into(),
    })
}

impl fmt::Display for Stop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Stop {}

/// Write one line to stdout without triggering `clippy::print_stdout`.
pub(super) fn write_stdout(s: &str) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{s}");
}

/// Write one line to stderr without triggering `clippy::print_stderr`.
pub(super) fn write_stderr(s: &str) {
    let mut err = std::io::stderr().lock();
    let _ = writeln!(err, "{s}");
}

/// Now, to the second, in the form Python's
/// `datetime.now(timezone.utc).isoformat(timespec="seconds")` writes.
pub(super) fn now_stamp() -> String {
    Utc::now().format("%Y-%m-%dT%H:%M:%S+00:00").to_string()
}

/// The first `n` characters (not bytes) of `s`.
pub(super) fn head(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((index, _)) => &s[..index],
        None => s,
    }
}

fn is_line_break(c: char) -> bool {
    matches!(
        c,
        '\n' | '\r'
            | '\x0b'
            | '\x0c'
            | '\x1c'
            | '\x1d'
            | '\x1e'
            | '\u{85}'
            | '\u{2028}'
            | '\u{2029}'
    )
}

/// `str.splitlines()`: every line boundary Python knows, `\r\n` as one, and
/// no empty last line.
pub(super) fn split_lines(s: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut chars = s.char_indices().peekable();
    while let Some((index, c)) = chars.next() {
        if !is_line_break(c) {
            continue;
        }
        lines.push(&s[start..index]);
        start = index + c.len_utf8();
        if c == '\r'
            && let Some(&(next, '\n')) = chars.peek()
        {
            chars.next();
            start = next + 1;
        }
    }
    if start < s.len() {
        lines.push(&s[start..]);
    }
    lines
}

/// `str.strip()`.
pub(super) fn strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c))
}

/// The last line a test printed, cut to 160 characters.
pub(super) fn last_line(output: &[u8]) -> String {
    let text = String::from_utf8_lossy(output);
    split_lines(strip(&text))
        .last()
        .map_or_default(|line| head(line, 160).to_string())
}

/// How Python prints a JSON value with `%s`: `None` for null or missing.
pub(super) fn py_display(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => "None".to_string(),
        Some(Value::String(text)) => text.clone(),
        Some(Value::Bool(true)) => "True".to_string(),
        Some(Value::Bool(false)) => "False".to_string(),
        Some(other) => canonical_json(other),
    }
}

pub(super) fn opt_display(value: Option<&str>) -> &str {
    value.unwrap_or("None")
}

/// C's `%.{precision}g`, which is Python's: `precision` significant digits,
/// plain decimals for an exponent from -4 up to the precision and
/// scientific notation with a two-digit exponent otherwise, trailing zeros
/// dropped.
pub(super) fn format_g(value: f64, precision: usize) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    if value == 0.0 {
        return if value.is_sign_negative() { "-0" } else { "0" }.to_string();
    }
    let precision = precision.max(1);
    // The exponent of the value once it is rounded to `precision` digits.
    let scientific = format!("{value:.digits$e}", digits = precision - 1);
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i64 = exponent.parse().unwrap_or(0);
    let trimmed = |digits: &str| -> String {
        if digits.contains('.') {
            digits
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_string()
        } else {
            digits.to_string()
        }
    };
    let precision_i64 = i64::try_from(precision).unwrap_or(i64::MAX);
    if exponent < -4 || exponent >= precision_i64 {
        format!(
            "{}e{}{:02}",
            trimmed(mantissa),
            if exponent < 0 { '-' } else { '+' },
            exponent.unsigned_abs()
        )
    } else {
        let decimals =
            usize::try_from(precision_i64.saturating_sub(1).saturating_sub(exponent)).unwrap_or(0);
        trimmed(&format!("{value:.decimals$}"))
    }
}

/// `~` and `~/rest` under the home directory; anything else as given.
pub(super) fn expand_user(path: &Path) -> PathBuf {
    if let Ok(rest) = path.strip_prefix("~") {
        if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(home).join(rest);
        }
        if let Some(dirs) = directories::BaseDirs::new() {
            return dirs.home_dir().join(rest);
        }
    }
    path.to_path_buf()
}

/// `os.path.abspath`: absolute and normalized, symlinks left alone.
pub(super) fn abspath(path: &Path) -> anyhow::Result<PathBuf> {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .context("cannot read the current directory")?
            .join(path)
    };
    let mut out = PathBuf::new();
    for component in joined.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    Ok(out)
}

pub(super) fn utf8(path: &Path) -> anyhow::Result<&str> {
    path.to_str()
        .with_context(|| format!("path is not UTF-8: {}", path.display()))
}

pub(super) fn file_name(path: &Path) -> String {
    path.file_name()
        .map_or_default(|name| name.to_string_lossy().into_owned())
}
