//! Witness command allowlist parser (`vestige.toml` and `.vestige/witness.toml`).

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WitnessConfig {
    /// Exact commands, in file order, without duplicates.
    pub commands: Vec<String>,
    /// Junit report path (relative to repository root) per command.
    pub junit: Vec<(String, String)>,
}

impl WitnessConfig {
    pub fn is_allowed(&self, command: &str) -> bool {
        let c = command.trim();
        !c.is_empty() && self.commands.iter().any(|a| a == c)
    }

    pub fn junit_for(&self, command: &str) -> Option<&str> {
        let c = command.trim();
        self.junit
            .iter()
            .find(|(k, _)| k == c)
            .map(|(_, v)| v.as_str())
    }

    /// Append `other`'s entries after `self`'s without duplicates.
    pub fn merge(mut self, other: WitnessConfig) -> WitnessConfig {
        for c in other.commands {
            if !self.commands.contains(&c) {
                self.commands.push(c);
            }
        }
        for (k, v) in other.junit {
            if !self.junit.iter().any(|(x, _)| *x == k) {
                self.junit.push((k, v));
            }
        }
        self
    }

    pub fn parse(text: &str) -> WitnessConfig {
        let mut out = WitnessConfig::default();
        let mut table = String::new();
        let mut lines = text.lines();
        while let Some(raw) = lines.next() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(inner) = line.strip_prefix('[')
                && !inner.starts_with('[')
            {
                if let Some((name, _)) = inner.split_once(']') {
                    table = name.trim().to_string();
                }
                continue;
            }
            match table.as_str() {
                "witness" => {
                    let Some((key, rest)) = line.split_once('=') else {
                        continue;
                    };
                    if key.trim() != "commands" {
                        continue;
                    }
                    let mut value = rest.trim().to_string();
                    while value.starts_with('[') && !array_closed(&value) {
                        let Some(next) = lines.next() else { break };
                        value.push('\n');
                        value.push_str(next.trim());
                    }
                    for c in strings_in_array(&value) {
                        let c = c.trim().to_string();
                        if !c.is_empty() && !out.commands.contains(&c) {
                            out.commands.push(c);
                        }
                    }
                }
                "witness.junit" => {
                    let Some((key, after)) = take_string(line) else {
                        continue;
                    };
                    let Some(after) = after.trim_start().strip_prefix('=') else {
                        continue;
                    };
                    let Some((path, _)) = take_string(after.trim_start()) else {
                        continue;
                    };
                    let key = key.trim().to_string();
                    if !key.is_empty()
                        && !path.is_empty()
                        && !out.junit.iter().any(|(k, _)| *k == key)
                    {
                        out.junit.push((key, path));
                    }
                }
                _ => {}
            }
        }
        out
    }
}

fn take_string(s: &str) -> Option<(String, &str)> {
    let mut chars = s.char_indices();
    let (_, quote) = chars.next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let mut out = String::new();
    let mut escaped = false;
    for (i, c) in chars {
        if quote == '"' && escaped {
            out.push(match c {
                'n' => '\n',
                't' => '\t',
                'r' => '\r',
                other => other,
            });
            escaped = false;
        } else if quote == '"' && c == '\\' {
            escaped = true;
        } else if c == quote {
            return Some((out, s.get(i + c.len_utf8()..).unwrap_or("")));
        } else {
            out.push(c);
        }
    }
    None
}

fn strings_in_array(value: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = value.trim().strip_prefix('[').unwrap_or("");
    loop {
        rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == ',');
        if rest.starts_with('#') {
            rest = rest.split_once('\n').map_or("", |(_, r)| r);
            continue;
        }
        match take_string(rest) {
            Some((s, after)) => {
                out.push(s);
                rest = after;
            }
            None => return out,
        }
    }
}

fn array_closed(value: &str) -> bool {
    let mut rest = value.trim().strip_prefix('[').unwrap_or("");
    loop {
        rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == ',');
        if rest.starts_with(']') {
            return true;
        }
        if rest.starts_with('#') {
            match rest.split_once('\n') {
                Some((_, r)) => rest = r,
                None => return false,
            }
            continue;
        }
        match take_string(rest) {
            Some((_, after)) => rest = after,
            None => return false,
        }
    }
}
