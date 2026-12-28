use std::collections::{HashMap, HashSet};

use super::quoting::{extract_command_substitutions, is_valid_ident};
use super::tokenize::{normalize_command_head, shell_base, split_statements, tokenize_words};
use super::vars::{flag_requests_command_string, record_assignment, substitute_vars};
use super::{ENode, SlotId, SlottedEGraph};

fn unwrap_shell_and_normalize_into(
    expr: &str,
    depth: usize,
    bindings: &mut HashMap<String, String>,
    bound_slots: &mut HashMap<String, SlotId>,
    local_vars: &mut HashSet<String>,
    next_slot: &mut usize,
    out_stmts: &mut Vec<Vec<String>>,
) {
    if depth >= 8 {
        out_stmts.push(vec![
            "__depth_limit_exceeded__".to_string(),
            expr.trim().to_string(),
        ]);
        return;
    }
    for stmt in split_statements(expr) {
        // Also recursively inspect embedded command substitutions `$(...)` and backticks
        // (including inside double quotes!).
        for sub_expr in extract_command_substitutions(&stmt) {
            unwrap_shell_and_normalize_into(
                &sub_expr,
                depth + 1,
                bindings,
                bound_slots,
                local_vars,
                next_slot,
                out_stmts,
            );
        }

        let mut raw_tokens = tokenize_words(&stmt);
        if raw_tokens.is_empty() {
            continue;
        }

        // Handle `export`, `local`, `readonly`, `declare`, `typeset` variable bindings.
        if let Some(first) = raw_tokens.first()
            && matches!(
                first.text.as_str(),
                "export" | "local" | "readonly" | "declare" | "typeset"
            )
        {
            for arg in raw_tokens.iter().skip(1) {
                if arg.text.starts_with('-') {
                    continue;
                }
                if let Some((lhs, rhs)) = arg.text.split_once('=') {
                    let clean_lhs = lhs.strip_suffix('+').unwrap_or(lhs);
                    if is_valid_ident(clean_lhs) {
                        record_assignment(
                            clean_lhs,
                            rhs,
                            arg.no_expand,
                            bindings,
                            bound_slots,
                            local_vars,
                            next_slot,
                        );
                    }
                } else if is_valid_ident(&arg.text) && first.text != "export" {
                    local_vars.insert(arg.text.clone());
                }
            }
            continue;
        }

        // Handle `for VAR in ...` and `read [-r ...] VAR` local variable binders.
        if raw_tokens.first().is_some_and(|t| t.text == "for")
            && let Some(var_tok) = raw_tokens.get(1)
            && is_valid_ident(&var_tok.text)
        {
            bindings.remove(&var_tok.text);
            local_vars.insert(var_tok.text.clone());
            let slot = SlotId(*next_slot);
            *next_slot += 1;
            bound_slots.insert(var_tok.text.clone(), slot);
            continue;
        }
        if matches!(
            raw_tokens.first().map(|t| t.text.as_str()),
            Some("do" | "done" | "then" | "fi" | "else")
        ) {
            raw_tokens.remove(0);
            if raw_tokens.is_empty() {
                continue;
            }
        }

        // Consume leading `VAR=VALUE` shell assignments and wrapper binaries (`env`, `command`, `exec`, `builtin`).
        let mut preserve_command_v = false;
        loop {
            if let Some(first) = raw_tokens.first().cloned()
                && let Some((lhs, rhs)) = first.text.split_once('=')
            {
                let clean_lhs = lhs.strip_suffix('+').unwrap_or(lhs);
                if is_valid_ident(clean_lhs) {
                    record_assignment(
                        clean_lhs,
                        rhs,
                        first.no_expand,
                        bindings,
                        bound_slots,
                        local_vars,
                        next_slot,
                    );
                    raw_tokens.remove(0);
                    continue;
                }
            }
            if let Some(first) = raw_tokens.first() {
                let first_base = shell_base(&first.text).to_ascii_lowercase();
                if first_base == "command"
                    && raw_tokens
                        .iter()
                        .skip(1)
                        .take_while(|t| t.text.starts_with('-') && t.text != "--")
                        .any(|t| t.text.contains('v') || t.text.contains('V'))
                {
                    preserve_command_v = true;
                    break;
                }
                if matches!(first_base.as_str(), "env" | "command" | "exec" | "builtin") {
                    raw_tokens.remove(0);
                    let mut split_string_payload: Option<String> = None;
                    while let Some(flag_tok) = raw_tokens.first().cloned() {
                        if !flag_tok.text.starts_with('-') || flag_tok.text == "-" {
                            break;
                        }
                        raw_tokens.remove(0);
                        if flag_tok.text == "--" {
                            break;
                        }
                        if first_base == "env" {
                            if matches!(
                                flag_tok.text.as_str(),
                                "-C" | "--chdir" | "-P" | "--altpath"
                            ) {
                                if !raw_tokens.is_empty() {
                                    raw_tokens.remove(0);
                                }
                            } else if matches!(flag_tok.text.as_str(), "-u" | "--unset") {
                                if !raw_tokens.is_empty() {
                                    let unset_var = raw_tokens.remove(0);
                                    bindings.remove(&unset_var.text);
                                }
                            } else if let Some(v) = flag_tok.text.strip_prefix("--unset=") {
                                bindings.remove(v);
                            } else if matches!(flag_tok.text.as_str(), "-S" | "--split-string") {
                                if !raw_tokens.is_empty() {
                                    let s = raw_tokens.remove(0).text;
                                    let tail: Vec<String> =
                                        raw_tokens.drain(..).map(|t| t.text).collect();
                                    split_string_payload = Some(if tail.is_empty() {
                                        s
                                    } else {
                                        format!("{s} {}", tail.join(" "))
                                    });
                                }
                                break;
                            } else if let Some(s) = flag_tok.text.strip_prefix("--split-string=") {
                                let tail: Vec<String> =
                                    raw_tokens.drain(..).map(|t| t.text).collect();
                                split_string_payload = Some(if tail.is_empty() {
                                    s.to_string()
                                } else {
                                    format!("{s} {}", tail.join(" "))
                                });
                                break;
                            }
                        }
                    }
                    if let Some(split_cmd) = split_string_payload {
                        unwrap_shell_and_normalize_into(
                            &split_cmd,
                            depth + 1,
                            bindings,
                            bound_slots,
                            local_vars,
                            next_slot,
                            out_stmts,
                        );
                        raw_tokens.clear();
                        break;
                    }
                    continue;
                }
            }
            break;
        }
        if raw_tokens.is_empty() {
            continue;
        }

        // `read [-r ...] VAR` binds local variable(s) to positional alpha slots.
        if !preserve_command_v
            && raw_tokens
                .first()
                .is_some_and(|t| shell_base(&t.text) == "read")
        {
            let mut norm_read = vec!["read".to_string()];
            let mut i = 1_usize;
            while let Some(arg) = raw_tokens.get(i) {
                if arg.text.starts_with('-') {
                    norm_read.push(arg.text.clone());
                    if matches!(arg.text.as_str(), "-p" | "-n" | "-N" | "-t" | "-d" | "-u") {
                        if let Some(val) = raw_tokens.get(i + 1) {
                            norm_read.push(val.text.clone());
                        }
                        i += 2;
                        continue;
                    }
                } else if is_valid_ident(&arg.text) {
                    bindings.remove(&arg.text);
                    local_vars.insert(arg.text.clone());
                    let slot = *bound_slots.entry(arg.text.clone()).or_insert_with(|| {
                        let s = SlotId(*next_slot);
                        *next_slot += 1;
                        s
                    });
                    norm_read.push(format!("$slot{}", slot.0));
                }
                i += 1;
            }
            out_stmts.push(norm_read);
            continue;
        }

        // Unwrap nested shell wrapper (`sh`/`bash`/`zsh`/`dash` with `-c`/`-lc` -> ONLY `argv[start_idx]`!).
        let head = raw_tokens.first().map_or("", |tok| tok.text.as_str());
        let base = shell_base(head).to_ascii_lowercase();
        if !preserve_command_v && matches!(base.as_str(), "sh" | "bash" | "zsh" | "dash") {
            let mut flag_idx = 1_usize;
            let mut c_payload_idx: Option<usize> = None;
            while let Some(arg) = raw_tokens.get(flag_idx) {
                if arg.text == "--" || !arg.text.starts_with('-') {
                    break;
                }
                if flag_requests_command_string(&arg.text) {
                    c_payload_idx = Some(flag_idx + 1);
                    break;
                }
                flag_idx += 1;
            }
            if let Some(start_idx) = c_payload_idx
                && let Some(script_tok) = raw_tokens.get(start_idx)
            {
                let mut child_bindings = bindings.clone();
                if let Some(pos_args) = raw_tokens.get(start_idx + 1..) {
                    for (p_idx, pos_tok) in pos_args.iter().enumerate() {
                        let resolved_pos = if pos_tok.no_expand {
                            pos_tok.text.clone()
                        } else {
                            substitute_vars(
                                &pos_tok.text,
                                bindings,
                                bound_slots,
                                local_vars,
                                next_slot,
                            )
                        };
                        child_bindings.insert(p_idx.to_string(), resolved_pos);
                    }
                }
                let script_expanded = if script_tok.no_expand {
                    script_tok.text.clone()
                } else {
                    substitute_vars(
                        &script_tok.text,
                        bindings,
                        bound_slots,
                        local_vars,
                        next_slot,
                    )
                };
                unwrap_shell_and_normalize_into(
                    &script_expanded,
                    depth + 1,
                    &mut child_bindings,
                    bound_slots,
                    local_vars,
                    next_slot,
                    out_stmts,
                );
                continue;
            }
        }
        if !preserve_command_v && base == "eval" && raw_tokens.len() >= 2 {
            let nested: Vec<String> = raw_tokens
                .get(1..)
                .unwrap_or(&[])
                .iter()
                .map(|tok| {
                    if tok.no_expand {
                        tok.text.clone()
                    } else {
                        substitute_vars(&tok.text, bindings, bound_slots, local_vars, next_slot)
                    }
                })
                .collect();
            let joined = nested.join(" ");
            unwrap_shell_and_normalize_into(
                &joined,
                depth + 1,
                bindings,
                bound_slots,
                local_vars,
                next_slot,
                out_stmts,
            );
            continue;
        }

        let mut substituted: Vec<String> = raw_tokens
            .into_iter()
            .map(|tok| {
                if tok.no_expand {
                    tok.text
                } else {
                    substitute_vars(&tok.text, bindings, bound_slots, local_vars, next_slot)
                }
            })
            .collect();

        // Normalize `cat < .env` single-input redirection into equivalent argument order when
        // `<` immediately precedes a file operand on stdin-reading commands, or keep normalized tokens.
        if let Some(cmd_tok) = substituted.first_mut() {
            *cmd_tok = normalize_command_head(cmd_tok);
        }

        // Only case-fold SQL statements (e.g. `DROP TABLE Foo`, `TRUNCATE TABLE Bar`),
        // NEVER POSIX `/usr/bin/truncate -s 0 /tmp/MyFile`!
        let is_sql_casefold = matches!(
            substituted.first().map(String::as_str),
            Some("drop" | "delete" | "truncate" | "alter" | "select" | "insert" | "update")
        ) && substituted.get(1).is_some_and(|second| {
            matches!(
                second.to_ascii_lowercase().as_str(),
                "table" | "database" | "schema" | "index" | "view" | "from" | "into" | "if" | "*"
            )
        });

        let normalized_toks: Vec<String> = substituted
            .into_iter()
            .enumerate()
            .map(|(idx, tok)| {
                if is_sql_casefold
                    || (idx == 0 && !tok.starts_with("./") && !tok.starts_with("../"))
                {
                    tok.to_ascii_lowercase()
                } else {
                    tok
                }
            })
            .collect();
        out_stmts.push(normalized_toks);
    }
}

/// Exposes normalized statement token lists without re-joining/losing quote boundaries.
pub fn split_for_exec_token_lists(expr: &str) -> Vec<Vec<String>> {
    let mut bindings = HashMap::new();
    let mut bound_slots = HashMap::new();
    let mut local_vars = HashSet::new();
    let mut next_slot = 0_usize;
    let mut stmts = Vec::new();
    unwrap_shell_and_normalize_into(
        expr,
        0,
        &mut bindings,
        &mut bound_slots,
        &mut local_vars,
        &mut next_slot,
        &mut stmts,
    );
    stmts
}

/// Exposes normalized statement segmentation for `seccomp_fence` subshell checks.
pub fn split_for_exec_segments(expr: &str) -> Vec<String> {
    split_for_exec_token_lists(expr)
        .into_iter()
        .map(|toks| toks.join(" "))
        .collect()
}

/// Computes canonical alpha-equivalent string form via `SlottedEGraph` construction.
pub fn canonical_eclass_form(expr: &str) -> String {
    let mut bindings = HashMap::new();
    let mut bound_slots = HashMap::new();
    let mut local_vars = HashSet::new();
    let mut next_slot = 0_usize;
    let mut stmts = Vec::new();
    unwrap_shell_and_normalize_into(
        expr,
        0,
        &mut bindings,
        &mut bound_slots,
        &mut local_vars,
        &mut next_slot,
        &mut stmts,
    );

    let mut graph = SlottedEGraph::new();
    let mut stmt_eclasses = Vec::with_capacity(stmts.len());
    for toks in &stmts {
        // Normalize `cmd < target` -> `cmd target` for stdin redirection equivalence (`cat <.env` == `cat .env`).
        let mut filtered: Vec<&str> = Vec::with_capacity(toks.len());
        let mut idx = 0_usize;
        while let Some(tok) = toks.get(idx) {
            if tok == "<"
                && idx > 0
                && let Some(target) = toks.get(idx + 1)
            {
                filtered.push(target.as_str());
                idx += 2;
                continue;
            }
            filtered.push(tok.as_str());
            idx += 1;
        }

        let mut child_ids = Vec::with_capacity(filtered.len());
        for tok in &filtered {
            let id = if let Some(rest) = tok.strip_prefix("$slot") {
                if let Ok(slot_num) = rest.parse::<usize>() {
                    graph.add_node(ENode::Slot(SlotId(slot_num)))
                } else {
                    graph.add_node(ENode::Atom((*tok).to_string()))
                }
            } else {
                graph.add_node(ENode::Atom((*tok).to_string()))
            };
            child_ids.push(id);
        }
        stmt_eclasses.push(graph.add_node(ENode::Seq(child_ids)));
    }
    let root = graph.add_node(ENode::Seq(stmt_eclasses));
    graph.rebuild();
    let _verified_root = graph.find(root);

    stmts
        .into_iter()
        .map(|toks| {
            let mut out = Vec::with_capacity(toks.len());
            let mut idx = 0_usize;
            while let Some(tok) = toks.get(idx) {
                if tok == "<"
                    && idx > 0
                    && let Some(target) = toks.get(idx + 1)
                {
                    out.push(target.clone());
                    idx += 2;
                    continue;
                }
                out.push(tok.clone());
                idx += 1;
            }
            out.join(" ")
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// Computes canonical BLAKE3 e-class digest collapsing variable-renamed and wrapper-nested
/// bypass expressions into identical hashes without hardcoded identifier lists.
pub fn canonical_eclass_hash(expr: &str) -> [u8; 32] {
    let form = canonical_eclass_form(expr);
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"vestige:slotted-egraph:v1");
    hasher.update(form.as_bytes());
    *hasher.finalize().as_bytes()
}
