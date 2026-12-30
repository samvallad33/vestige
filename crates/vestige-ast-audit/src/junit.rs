//! CI Gate: Fail if a cargo-nextest JUnit report contains skipped tests,
//! failures, errors, or zero executed tests.
//!
//! Pure-Rust replacement for `scripts/check-nextest-junit.py`.

use std::fs;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JunitReport {
    pub total_tests: usize,
    pub total_failures: usize,
    pub total_errors: usize,
    pub skipped_cases: Vec<String>,
}

impl JunitReport {
    pub fn is_passing(&self) -> bool {
        self.total_tests > 0
            && self.total_failures == 0
            && self.total_errors == 0
            && self.skipped_cases.is_empty()
    }
}

pub fn check_junit_file(path: &Path) -> Result<JunitReport, String> {
    if !path.is_file() {
        return Err(format!("JUnit file not found: {}", path.display()));
    }
    let xml = fs::read_to_string(path)
        .map_err(|e| format!("failed to read JUnit file {}: {e}", path.display()))?;
    parse_junit_xml(&xml)
}

pub fn parse_junit_xml(xml: &str) -> Result<JunitReport, String> {
    let mut total_tests = 0usize;
    let mut total_failures = 0usize;
    let mut total_errors = 0usize;
    let mut skipped_cases = Vec::new();
    let mut saw_suite = false;

    let mut current_suite = String::new();
    let mut current_case: Option<String> = None;

    let bytes = xml.as_bytes();
    let mut pos = 0usize;
    while let Some(rel_lt) = xml.get(pos..).and_then(|s| s.find('<')) {
        let start = pos + rel_lt;
        let Some(after_lt) = xml.get(start + 1..) else {
            break;
        };
        if after_lt.starts_with("!--") {
            if let Some(end_c) = after_lt.find("-->") {
                pos = start + 1 + end_c + 3;
                continue;
            }
            return Err("unterminated XML comment in JUnit file".to_string());
        }
        if after_lt.starts_with("![CDATA[") {
            if let Some(end_c) = after_lt.find("]]>") {
                pos = start + 1 + end_c + 3;
                continue;
            }
            return Err("unterminated CDATA section in JUnit file".to_string());
        }
        let Some(end_gt) = find_tag_end(bytes, start + 1) else {
            return Err("unterminated XML tag in JUnit file".to_string());
        };
        let raw_tag = xml.get(start + 1..end_gt).unwrap_or("").trim();
        pos = end_gt + 1;

        if raw_tag.is_empty() || raw_tag.starts_with('?') || raw_tag.starts_with('!') {
            continue;
        }
        if let Some(close_name) = raw_tag.strip_prefix('/') {
            let name = close_name.trim();
            if name == "testcase" {
                current_case = None;
            } else if name == "testsuite" {
                current_suite.clear();
            }
            continue;
        }

        let self_closing = raw_tag.ends_with('/');
        let inner = raw_tag.strip_suffix('/').unwrap_or(raw_tag).trim();
        let name_end = inner.find(char::is_whitespace).unwrap_or(inner.len());
        let tag_name = inner.get(..name_end).unwrap_or("");
        let attr_str = inner.get(name_end..).unwrap_or("");

        match tag_name {
            "testsuite" => {
                saw_suite = true;
                total_tests =
                    total_tests.saturating_add(parse_usize_attr(attr_str, "tests").unwrap_or(0));
                total_failures = total_failures
                    .saturating_add(parse_usize_attr(attr_str, "failures").unwrap_or(0));
                total_errors =
                    total_errors.saturating_add(parse_usize_attr(attr_str, "errors").unwrap_or(0));
                current_suite = parse_attr(attr_str, "name").unwrap_or_default();
                if self_closing {
                    current_suite.clear();
                }
            }
            "testcase" => {
                if !self_closing {
                    let case_name =
                        parse_attr(attr_str, "name").unwrap_or_else(|| "<unnamed>".to_string());
                    current_case = Some(format!("{current_suite}::{case_name}"));
                }
            }
            "skipped" => {
                if let Some(case) = &current_case {
                    skipped_cases.push(case.clone());
                } else {
                    skipped_cases.push(format!("{current_suite}::<unnamed>"));
                }
            }
            _ => {}
        }
    }

    if !saw_suite {
        return Err("invalid JUnit XML: no <testsuite> element found".to_string());
    }

    Ok(JunitReport {
        total_tests,
        total_failures,
        total_errors,
        skipped_cases,
    })
}

fn find_tag_end(bytes: &[u8], mut i: usize) -> Option<usize> {
    let mut quote: Option<u8> = None;
    while let Some(&b) = bytes.get(i) {
        match quote {
            Some(q) => {
                if b == q {
                    quote = None;
                }
            }
            None => match b {
                b'"' | b'\'' => quote = Some(b),
                b'>' => return Some(i),
                _ => {}
            },
        }
        i += 1;
    }
    None
}

fn parse_usize_attr(attrs: &str, key: &str) -> Option<usize> {
    parse_attr(attrs, key)?.trim().parse::<usize>().ok()
}

fn parse_attr(attrs: &str, key: &str) -> Option<String> {
    let bytes = attrs.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
            i += 1;
        }
        let k_start = i;
        while let Some(&b) = bytes.get(i) {
            if b.is_ascii_whitespace() || b == b'=' {
                break;
            }
            i += 1;
        }
        let k = attrs.get(k_start..i).unwrap_or("");
        while bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
            i += 1;
        }
        if bytes.get(i) != Some(&b'=') {
            i += 1;
            continue;
        }
        i += 1;
        while bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
            i += 1;
        }
        let Some(&q) = bytes.get(i) else {
            break;
        };
        if q != b'"' && q != b'\'' {
            i += 1;
            continue;
        }
        i += 1;
        let v_start = i;
        while let Some(&b) = bytes.get(i) {
            if b == q {
                let v = attrs.get(v_start..i).unwrap_or("");
                if k == key {
                    return Some(v.to_string());
                }
                i += 1;
                break;
            }
            i += 1;
        }
    }
    None
}
