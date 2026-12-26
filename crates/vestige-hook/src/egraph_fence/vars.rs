use std::collections::{HashMap, HashSet};

use super::SlotId;
use super::quoting::{is_positional_ident, is_valid_ident};

fn parse_brace_expansion(inner: &str) -> Option<(&str, Option<(&str, &str)>)> {
    for op in [":-", ":=", "-", "="] {
        if let Some(pos) = inner.find(op) {
            let name = inner.get(..pos)?;
            if is_valid_ident(name) || is_positional_ident(name) {
                let rhs = inner.get(pos + op.len()..).unwrap_or("");
                return Some((name, Some((op, rhs))));
            }
        }
    }
    if is_valid_ident(inner) || is_positional_ident(inner) {
        return Some((inner, None));
    }
    None
}

fn resolve_var_ref(
    name: &str,
    default_spec: Option<(&str, &str)>,
    bindings: &mut HashMap<String, String>,
    bound_slots: &mut HashMap<String, SlotId>,
    local_vars: &HashSet<String>,
    next_slot: &mut usize,
) -> String {
    if let Some((op, raw_def)) = default_spec {
        let def_clean = raw_def.trim_matches(['"', '\'']);
        let def_resolved = substitute_vars(def_clean, bindings, bound_slots, local_vars, next_slot);
        match bindings.get(name).cloned() {
            Some(val) if !val.is_empty() || matches!(op, "-" | "=") => return val,
            _ if bound_slots.contains_key(name) || local_vars.contains(name) => {
                let slot = *bound_slots.entry(name.to_string()).or_insert_with(|| {
                    let s = SlotId(*next_slot);
                    *next_slot += 1;
                    s
                });
                return format!("$slot{}", slot.0);
            }
            _ => {
                if matches!(op, ":=" | "=") {
                    bindings.insert(name.to_string(), def_resolved.clone());
                }
                return def_resolved;
            }
        }
    }
    if let Some(val) = bindings.get(name) {
        return val.clone();
    }
    if bound_slots.contains_key(name) || local_vars.contains(name) {
        let slot = *bound_slots.entry(name.to_string()).or_insert_with(|| {
            let s = SlotId(*next_slot);
            *next_slot += 1;
            s
        });
        return format!("$slot{}", slot.0);
    }
    // Preserve unbound free environment variables ($TMPDIR vs $HOME) distinctly!
    format!("${name}")
}

pub(super) fn substitute_vars(
    tok: &str,
    bindings: &mut HashMap<String, String>,
    bound_slots: &mut HashMap<String, SlotId>,
    local_vars: &HashSet<String>,
    next_slot: &mut usize,
) -> String {
    let mut out = String::new();
    let chars: Vec<char> = tok.chars().collect();
    let mut i = 0_usize;
    while let Some(&ch) = chars.get(i) {
        if ch == '$' {
            if chars.get(i + 1) == Some(&'{') {
                let mut depth = 1_usize;
                let mut j = i + 2;
                let mut inner = String::new();
                while let Some(&c) = chars.get(j) {
                    if c == '{' {
                        depth += 1;
                    } else if c == '}' {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    inner.push(c);
                    j += 1;
                }
                if depth == 0
                    && let Some((name, def_spec)) = parse_brace_expansion(&inner)
                {
                    let rep = resolve_var_ref(
                        name,
                        def_spec,
                        bindings,
                        bound_slots,
                        local_vars,
                        next_slot,
                    );
                    out.push_str(&rep);
                    i = j + 1;
                    continue;
                }
            } else {
                let mut j = i + 1;
                let mut name = String::new();
                if let Some(&first_c) = chars.get(j)
                    && first_c.is_ascii_digit()
                {
                    name.push(first_c);
                    j += 1;
                } else {
                    while let Some(&c) = chars.get(j) {
                        if c.is_ascii_alphanumeric() || c == '_' {
                            name.push(c);
                            j += 1;
                        } else {
                            break;
                        }
                    }
                }
                if is_valid_ident(&name) || is_positional_ident(&name) {
                    let rep =
                        resolve_var_ref(&name, None, bindings, bound_slots, local_vars, next_slot);
                    out.push_str(&rep);
                    i = j;
                    continue;
                }
            }
        }
        out.push(ch);
        i += 1;
    }
    out
}

pub(super) fn flag_requests_command_string(flag: &str) -> bool {
    if flag == "-c" {
        return true;
    }
    flag.starts_with('-')
        && !flag.starts_with("--")
        && flag.len() > 1
        && flag.chars().skip(1).any(|ch| ch == 'c')
}

pub(super) fn record_assignment(
    lhs: &str,
    rhs: &str,
    no_expand: bool,
    bindings: &mut HashMap<String, String>,
    bound_slots: &mut HashMap<String, SlotId>,
    local_vars: &mut HashSet<String>,
    next_slot: &mut usize,
) {
    if rhs.starts_with('(') && rhs.ends_with(')') {
        bindings.remove(lhs);
        local_vars.insert(lhs.to_string());
        return;
    }
    if !no_expand && (rhs.contains("$(") || rhs.contains('`')) {
        bindings.remove(lhs);
        local_vars.insert(lhs.to_string());
        let slot = SlotId(*next_slot);
        *next_slot += 1;
        bound_slots.insert(lhs.to_string(), slot);
        return;
    }
    let resolved = if no_expand {
        rhs.to_string()
    } else {
        substitute_vars(rhs, bindings, bound_slots, local_vars, next_slot)
    };
    if let Some(rest) = resolved.strip_prefix("$slot")
        && let Ok(slot_num) = rest.parse::<usize>()
    {
        bindings.remove(lhs);
        local_vars.insert(lhs.to_string());
        bound_slots.insert(lhs.to_string(), SlotId(slot_num));
    } else if !no_expand
        && resolved.starts_with('$')
        && resolved
            .get(1..)
            .is_some_and(|n| is_positional_ident(n) || is_valid_ident(n))
    {
        bindings.remove(lhs);
        local_vars.insert(lhs.to_string());
        let slot = SlotId(*next_slot);
        *next_slot += 1;
        bound_slots.insert(lhs.to_string(), slot);
    } else {
        bound_slots.remove(lhs);
        bindings.insert(lhs.to_string(), resolved);
    }
}
