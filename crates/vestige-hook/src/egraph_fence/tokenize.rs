use super::quoting::{decode_ansi_c_quoted, ends_with_array_assign_prefix};

pub(super) fn split_statements(input: &str) -> Vec<String> {
    let mut stmts = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let mut array_paren_depth = 0_usize;
    let mut sub_paren_depth = 0_usize;
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0_usize;
    while let Some(&ch) = chars.get(i) {
        if escaped {
            cur.push(ch);
            escaped = false;
            i += 1;
            continue;
        }
        if ch == '\\' && quote != Some('\'') {
            escaped = true;
            cur.push(ch);
            i += 1;
            continue;
        }
        if quote.is_none() && ch == '$' && chars.get(i + 1) == Some(&'\'') {
            cur.push('$');
            cur.push('\'');
            let mut j = i + 2;
            while let Some(&c) = chars.get(j) {
                cur.push(c);
                if c == '\\'
                    && let Some(&nx) = chars.get(j + 1)
                {
                    cur.push(nx);
                    j += 2;
                    continue;
                }
                j += 1;
                if c == '\'' {
                    break;
                }
            }
            i = j;
            continue;
        }
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
            cur.push(ch);
            i += 1;
            continue;
        }
        if ch == '\'' || ch == '"' {
            quote = Some(ch);
            cur.push(ch);
            i += 1;
            continue;
        }
        if array_paren_depth > 0 {
            if ch == '(' {
                array_paren_depth += 1;
            } else if ch == ')' {
                array_paren_depth -= 1;
            }
            cur.push(ch);
            i += 1;
            continue;
        }
        if sub_paren_depth > 0 {
            if ch == '(' {
                sub_paren_depth += 1;
            } else if ch == ')' {
                sub_paren_depth -= 1;
            }
            cur.push(ch);
            i += 1;
            continue;
        }
        if ch == '$' && chars.get(i + 1) == Some(&'(') {
            sub_paren_depth = 1;
            cur.push('$');
            cur.push('(');
            i += 2;
            continue;
        }
        if ch == '(' && ends_with_array_assign_prefix(&cur) {
            array_paren_depth = 1;
            cur.push('(');
            i += 1;
            continue;
        }
        let next = chars.get(i + 1).copied();
        // Keep `&>`, `&>>`, `2>&1`, `<&0` redirections intact without splitting on `&`.
        if ch == '&' && next == Some('>') {
            cur.push('&');
            cur.push('>');
            if chars.get(i + 2) == Some(&'>') {
                cur.push('>');
                i += 3;
            } else {
                i += 2;
            }
            continue;
        }
        if (ch == '>' || ch == '<') && next == Some('&') {
            cur.push(ch);
            cur.push('&');
            i += 2;
            continue;
        }
        if ch == ';' || ch == '\n' || ch == '(' || ch == ')' {
            let trimmed = cur.trim();
            if !trimmed.is_empty() {
                stmts.push(trimmed.to_string());
            }
            cur.clear();
            i += 1;
            continue;
        }
        if (ch == '&' && next == Some('&'))
            || (ch == '|' && next == Some('|'))
            || (ch == '|' && next == Some('&'))
        {
            let trimmed = cur.trim();
            if !trimmed.is_empty() {
                stmts.push(trimmed.to_string());
            }
            cur.clear();
            i += 2;
            continue;
        }
        if ch == '|' || ch == '&' {
            let trimmed = cur.trim();
            if !trimmed.is_empty() {
                stmts.push(trimmed.to_string());
            }
            cur.clear();
            i += 1;
            continue;
        }
        cur.push(ch);
        i += 1;
    }
    let trimmed = cur.trim();
    if !trimmed.is_empty() {
        stmts.push(trimmed.to_string());
    }
    stmts
}

#[derive(Clone, Debug)]
pub(super) struct WordToken {
    pub(super) text: String,
    pub(super) no_expand: bool,
}

pub(super) fn tokenize_words(stmt: &str) -> Vec<WordToken> {
    let mut toks = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut cur_no_expand = true;
    let mut saw_no_expand_quote = false;
    let mut array_depth = 0_usize;
    let chars: Vec<char> = stmt.chars().collect();
    let mut i = 0_usize;

    let flush_cur = |toks: &mut Vec<WordToken>,
                     cur: &mut String,
                     saw_no_expand_quote: &mut bool,
                     cur_no_expand: &mut bool| {
        if !cur.is_empty() {
            toks.push(WordToken {
                text: std::mem::take(cur),
                no_expand: *saw_no_expand_quote && *cur_no_expand,
            });
            *cur_no_expand = true;
            *saw_no_expand_quote = false;
        }
    };

    while let Some(&ch) = chars.get(i) {
        if ch == '\\'
            && quote != Some('\'')
            && let Some(&nx) = chars.get(i + 1)
        {
            cur.push(nx);
            cur_no_expand = false;
            i += 2;
            continue;
        }
        if quote.is_none() && ch == '$' && chars.get(i + 1) == Some(&'\'') {
            let (decoded, next_i) = decode_ansi_c_quoted(&chars, i + 2);
            cur.push_str(&decoded);
            saw_no_expand_quote = true;
            i = next_i;
            continue;
        }
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            } else {
                cur.push(ch);
            }
            i += 1;
            continue;
        }
        if ch == '\'' || ch == '"' {
            if ch == '\'' {
                saw_no_expand_quote = true;
            } else {
                cur_no_expand = false;
            }
            quote = Some(ch);
            i += 1;
            continue;
        }
        if array_depth > 0 {
            if ch == '(' {
                array_depth += 1;
            } else if ch == ')' {
                array_depth -= 1;
            }
            cur.push(ch);
            i += 1;
            continue;
        }
        if ch == '(' && ends_with_array_assign_prefix(&cur) {
            array_depth = 1;
            cur.push('(');
            i += 1;
            continue;
        }
        if ch.is_whitespace() {
            flush_cur(
                &mut toks,
                &mut cur,
                &mut saw_no_expand_quote,
                &mut cur_no_expand,
            );
            i += 1;
            continue;
        }
        // Keep `2>&1`, `1>&2`, `>&2`, `<&0`, `&>file` fd-duplication redirections coherent,
        // while splitting `<.env` and `>.env` into `<` / `>` + target path token!
        if ch == '&' && chars.get(i + 1) == Some(&'>') {
            flush_cur(
                &mut toks,
                &mut cur,
                &mut saw_no_expand_quote,
                &mut cur_no_expand,
            );
            if chars.get(i + 2) == Some(&'>') {
                toks.push(WordToken {
                    text: "&>>".to_string(),
                    no_expand: true,
                });
                i += 3;
            } else {
                toks.push(WordToken {
                    text: "&>".to_string(),
                    no_expand: true,
                });
                i += 2;
            }
            continue;
        }
        if ch == '<' || ch == '>' {
            let cur_is_fd = !cur.is_empty() && cur.chars().all(|c| c.is_ascii_digit());
            if chars.get(i + 1) == Some(&'&') {
                let mut redir = if cur_is_fd {
                    std::mem::take(&mut cur)
                } else {
                    flush_cur(
                        &mut toks,
                        &mut cur,
                        &mut saw_no_expand_quote,
                        &mut cur_no_expand,
                    );
                    String::new()
                };
                redir.push(ch);
                redir.push('&');
                let mut j = i + 2;
                while let Some(&rc) = chars.get(j)
                    && (rc.is_ascii_digit() || rc == '-')
                {
                    redir.push(rc);
                    j += 1;
                }
                toks.push(WordToken {
                    text: redir,
                    no_expand: true,
                });
                cur_no_expand = true;
                saw_no_expand_quote = false;
                i = j;
                continue;
            }
            let prefix_fd = if cur_is_fd {
                std::mem::take(&mut cur)
            } else {
                flush_cur(
                    &mut toks,
                    &mut cur,
                    &mut saw_no_expand_quote,
                    &mut cur_no_expand,
                );
                String::new()
            };
            let mut op = prefix_fd;
            op.push(ch);
            if chars.get(i + 1) == Some(&ch) {
                op.push(ch);
                i += 2;
            } else {
                i += 1;
            }
            toks.push(WordToken {
                text: op,
                no_expand: true,
            });
            continue;
        }
        cur.push(ch);
        i += 1;
    }
    flush_cur(
        &mut toks,
        &mut cur,
        &mut saw_no_expand_quote,
        &mut cur_no_expand,
    );
    toks
}

pub(super) fn shell_base(cmd: &str) -> &str {
    let fwd = cmd.rsplit('/').next().unwrap_or(cmd);
    fwd.rsplit('\\').next().unwrap_or(fwd)
}

pub(super) fn normalize_command_head(cmd: &str) -> String {
    let norm = cmd.replace('\\', "/");
    if norm.starts_with("./") || norm.starts_with("../") {
        norm
    } else {
        shell_base(&norm).to_ascii_lowercase()
    }
}
