use super::{ShellAnalysis, git_subcommand};

pub(super) fn extract_mutating_command_targets(
    exe: &str,
    raw_words: &[String],
    unquoted: &[String],
    analysis: &mut ShellAnalysis,
) {
    let args = unquoted.get(1..).unwrap_or(&[]);
    let raw_args = raw_words.get(1..).unwrap_or(&[]);
    match exe {
        "tee" | "touch" | "rm" | "unlink" => {
            let mut after_dashdash = false;
            for (raw, clean) in raw_args.iter().zip(args.iter()) {
                if !after_dashdash && clean == "--" {
                    after_dashdash = true;
                    continue;
                }
                if !after_dashdash && clean.starts_with('-') {
                    continue;
                }
                record_target_word(raw, analysis);
            }
        }
        "truncate" => {
            let mut skip_next = false;
            let mut after_dashdash = false;
            for (raw, clean) in raw_args.iter().zip(args.iter()) {
                if skip_next {
                    skip_next = false;
                    continue;
                }
                if !after_dashdash && clean == "--" {
                    after_dashdash = true;
                    continue;
                }
                if !after_dashdash
                    && matches!(clean.as_str(), "-s" | "-r" | "--size" | "--reference")
                {
                    skip_next = true;
                    continue;
                }
                if !after_dashdash && clean.starts_with('-') {
                    continue;
                }
                record_target_word(raw, analysis);
            }
        }
        "chmod" | "chown" => {
            let mut after_dashdash = false;
            let mut took_spec = false;
            for (raw, clean) in raw_args.iter().zip(args.iter()) {
                if !after_dashdash && clean == "--" {
                    after_dashdash = true;
                    continue;
                }
                if !after_dashdash && clean.starts_with('-') {
                    continue;
                }
                if !took_spec {
                    took_spec = true;
                    continue;
                }
                record_target_word(raw, analysis);
            }
        }
        "cp" | "mv" | "install" => {
            let mut target_dir_raw: Option<&String> = None;
            let mut positionals: Vec<&String> = Vec::new();
            let mut take_t = false;
            let mut skip_next = false;
            let mut after_dashdash = false;
            for (raw, clean) in raw_args.iter().zip(args.iter()) {
                if take_t {
                    take_t = false;
                    target_dir_raw = Some(raw);
                    continue;
                }
                if skip_next {
                    skip_next = false;
                    continue;
                }
                if !after_dashdash && clean == "--" {
                    after_dashdash = true;
                    continue;
                }
                if !after_dashdash && matches!(clean.as_str(), "-t" | "--target-directory") {
                    take_t = true;
                    continue;
                }
                if !after_dashdash
                    && let Some(dir) = clean.strip_prefix("--target-directory=")
                    && !dir.is_empty()
                {
                    target_dir_raw = Some(raw);
                    continue;
                }
                if !after_dashdash && matches!(clean.as_str(), "-S" | "--suffix") {
                    skip_next = true;
                    continue;
                }
                if !after_dashdash && clean.starts_with('-') {
                    continue;
                }
                positionals.push(raw);
            }
            if let Some(dir_raw) = target_dir_raw {
                let cleaned_dir = unquote_word(dir_raw);
                if let Some(stripped) = cleaned_dir.strip_prefix("--target-directory=") {
                    if word_has_dynamic_expansion(dir_raw) {
                        analysis.has_dynamic_write = true;
                    } else {
                        push_static_target(stripped, analysis);
                    }
                } else {
                    record_target_word(dir_raw, analysis);
                }
            } else if let Some(last) = positionals.last() {
                record_target_word(last, analysis);
            }
        }
        "sed" => {
            let mut in_place = false;
            let mut has_expr_flag = false;
            let mut skip_next = false;
            let mut positionals: Vec<&String> = Vec::new();
            let mut after_dashdash = false;
            for (raw, clean) in raw_args.iter().zip(args.iter()) {
                if skip_next {
                    skip_next = false;
                    continue;
                }
                if !after_dashdash && clean == "--" {
                    after_dashdash = true;
                    continue;
                }
                if !after_dashdash
                    && (clean == "-i"
                        || clean == "--in-place"
                        || clean.starts_with("-i")
                        || clean.starts_with("--in-place=")
                        || (clean.starts_with('-')
                            && !clean.starts_with("--")
                            && !clean.starts_with("-e")
                            && !clean.starts_with("-f")
                            && clean.chars().skip(1).any(|c| c == 'i')))
                {
                    in_place = true;
                    continue;
                }
                if !after_dashdash
                    && (matches!(clean.as_str(), "-e" | "-f" | "--expression" | "--file")
                        || clean.starts_with("--expression=")
                        || clean.starts_with("--file=")
                        || (clean.starts_with("-e") && clean.len() > 2)
                        || (clean.starts_with("-f") && clean.len() > 2))
                {
                    has_expr_flag = true;
                    if matches!(clean.as_str(), "-e" | "-f" | "--expression" | "--file") {
                        skip_next = true;
                    }
                    continue;
                }
                if !after_dashdash && clean.starts_with('-') {
                    continue;
                }
                positionals.push(raw);
            }
            if in_place {
                let files_start = usize::from(!has_expr_flag && positionals.len() > 1);
                for raw in positionals.get(files_start..).unwrap_or(&[]) {
                    record_target_word(raw, analysis);
                }
            }
        }
        "dd" => {
            for (raw, clean) in raw_args.iter().zip(args.iter()) {
                if let Some(dest) = clean.strip_prefix("of=")
                    && !dest.is_empty()
                {
                    if word_has_dynamic_expansion(raw) {
                        analysis.has_dynamic_write = true;
                    } else {
                        push_static_target(dest, analysis);
                    }
                }
            }
        }
        "patch" => {
            let mut take_o = false;
            for (raw, clean) in raw_args.iter().zip(args.iter()) {
                if take_o {
                    take_o = false;
                    record_target_word(raw, analysis);
                    continue;
                }
                if clean == "-o" || clean == "--output" {
                    take_o = true;
                    continue;
                }
                if let Some(out) = clean.strip_prefix("-o").filter(|s| !s.is_empty()) {
                    if word_has_dynamic_expansion(raw) {
                        analysis.has_dynamic_write = true;
                    } else {
                        push_static_target(out, analysis);
                    }
                    continue;
                }
                if !clean.starts_with('-') {
                    record_target_word(raw, analysis);
                    break;
                }
            }
        }
        "git" => {
            if let Some((sub, idx)) = git_subcommand(unquoted)
                && sub.eq_ignore_ascii_case("mv")
                && let Some(dest) = raw_words.get(idx..).and_then(<[String]>::last)
            {
                record_target_word(dest, analysis);
            }
            if let Some((sub, idx)) = git_subcommand(unquoted)
                && sub.eq_ignore_ascii_case("apply")
                && raw_words
                    .get(idx..)
                    .is_some_and(|rest| rest.iter().any(|w| word_has_dynamic_expansion(w)))
            {
                analysis.has_dynamic_write = true;
            }
        }
        "set-content" | "out-file" | "add-content" => {
            let mut take_path = false;
            let mut skip_next = false;
            let mut first_pos: Option<&String> = None;
            for (raw, clean) in raw_args.iter().zip(args.iter()) {
                if take_path {
                    record_target_word(raw, analysis);
                    first_pos = None;
                    break;
                }
                if skip_next {
                    skip_next = false;
                    continue;
                }
                let low = clean.to_ascii_lowercase();
                if matches!(low.as_str(), "-path" | "-literalpath" | "-filepath") {
                    take_path = true;
                    continue;
                }
                if matches!(low.as_str(), "-value" | "-inputobject" | "-encoding") {
                    skip_next = true;
                    continue;
                }
                if !low.starts_with('-') && first_pos.is_none() {
                    first_pos = Some(raw);
                }
            }
            if let Some(raw) = first_pos {
                record_target_word(raw, analysis);
            }
        }
        _ => {}
    }
}

pub(super) fn record_target_word(raw: &str, analysis: &mut ShellAnalysis) {
    if word_has_dynamic_expansion(raw) {
        analysis.has_dynamic_write = true;
        return;
    }
    let clean = unquote_word(raw);
    push_static_target(&clean, analysis);
}

pub(super) fn push_static_target(clean: &str, analysis: &mut ShellAnalysis) {
    let trimmed = clean.trim();
    if trimmed.is_empty()
        || matches!(trimmed, "/dev/null" | "/dev/stdout" | "/dev/stderr" | "-")
        || trimmed.starts_with("/dev/fd/")
    {
        return;
    }
    let start = analysis
        .write_targets_before_cd
        .unwrap_or(0)
        .min(analysis.write_targets.len());
    if !analysis
        .write_targets
        .get(start..)
        .unwrap_or(&[])
        .iter()
        .any(|existing| existing == trimmed)
    {
        analysis.write_targets.push(trimmed.to_string());
    }
}

pub(in crate::tools::reflex) fn exe_basename(raw: &str) -> String {
    let unquoted = unquote_word(raw);
    let base = unquoted.rsplit(['/', '\\']).next().unwrap_or(&unquoted);
    base.strip_suffix(".exe")
        .unwrap_or(base)
        .to_ascii_lowercase()
}

/// True if `raw` contains unescaped shell expansion (`$`, `` ` ``) outside single quotes.
pub fn word_has_dynamic_expansion(raw: &str) -> bool {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for ch in raw.chars() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && !in_single {
            escaped = true;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            continue;
        }
        if !in_single && (ch == '$' || ch == '`') {
            return true;
        }
    }
    false
}

/// Remove POSIX shell outer quotes and handle backslash escapes outside single quotes.
pub fn unquote_word(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for ch in raw.chars() {
        if escaped {
            if in_double && !matches!(ch, '$' | '`' | '"' | '\\' | '\n') {
                out.push('\\');
            }
            out.push(ch);
            escaped = false;
            continue;
        }
        if ch == '\\' && !in_single {
            escaped = true;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            continue;
        }
        out.push(ch);
    }
    if escaped {
        out.push('\\');
    }
    out
}
