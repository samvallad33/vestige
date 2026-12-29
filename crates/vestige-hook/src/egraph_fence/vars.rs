use std::collections::{HashMap, HashSet};

use super::SlotId;
use super::quoting::{is_positional_ident, is_valid_ident};

/// Each `${a:-...}` level costs two steps, so this allows seven nested defaults.
const MAX_EXPANSION_DEPTH: usize = 16;
const MAX_EXPANSION_GROWTH_BYTES: usize = 64 * 1024;
/// The gate denies any command whose expanded tokens contain this.
const EXPANSION_LIMIT_MARKER: &str = "__depth_limit_exceeded__";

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
    depth: usize,
) -> String {
    if depth >= MAX_EXPANSION_DEPTH {
        return EXPANSION_LIMIT_MARKER.to_string();
    }
    if let Some((op, raw_def)) = default_spec {
        let def_clean = raw_def.trim_matches(['"', '\'']);
        let def_resolved = substitute_vars_depth(
            def_clean,
            bindings,
            bound_slots,
            local_vars,
            next_slot,
            depth + 1,
        );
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
    substitute_vars_depth(tok, bindings, bound_slots, local_vars, next_slot, 0)
}

fn substitute_vars_depth(
    tok: &str,
    bindings: &mut HashMap<String, String>,
    bound_slots: &mut HashMap<String, SlotId>,
    local_vars: &HashSet<String>,
    next_slot: &mut usize,
    depth: usize,
) -> String {
    if depth >= MAX_EXPANSION_DEPTH {
        return EXPANSION_LIMIT_MARKER.to_string();
    }
    let mut out = String::new();
    let max_len = tok.len().saturating_add(MAX_EXPANSION_GROWTH_BYTES);
    let chars: Vec<char> = tok.chars().collect();
    let mut i = 0_usize;
    while let Some(&ch) = chars.get(i) {
        if ch == '$' {
            if chars.get(i + 1) == Some(&'{') {
                // Named apart from the recursion `depth`: shadowing it disables the limit.
                let mut open_braces = 1_usize;
                let mut j = i + 2;
                let mut inner = String::new();
                while let Some(&c) = chars.get(j) {
                    if c == '{' {
                        open_braces += 1;
                    } else if c == '}' {
                        open_braces -= 1;
                        if open_braces == 0 {
                            break;
                        }
                    }
                    inner.push(c);
                    j += 1;
                }
                if open_braces == 0
                    && let Some((name, def_spec)) = parse_brace_expansion(&inner)
                {
                    let rep = resolve_var_ref(
                        name,
                        def_spec,
                        bindings,
                        bound_slots,
                        local_vars,
                        next_slot,
                        depth + 1,
                    );
                    if out.len().saturating_add(rep.len()) > max_len {
                        return EXPANSION_LIMIT_MARKER.to_string();
                    }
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
                    let rep = resolve_var_ref(
                        &name,
                        None,
                        bindings,
                        bound_slots,
                        local_vars,
                        next_slot,
                        depth + 1,
                    );
                    if out.len().saturating_add(rep.len()) > max_len {
                        return EXPANSION_LIMIT_MARKER.to_string();
                    }
                    out.push_str(&rep);
                    i = j;
                    continue;
                }
            }
        }
        if out.len().saturating_add(ch.len_utf8()) > max_len {
            return EXPANSION_LIMIT_MARKER.to_string();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_brace_expansion_hits_depth_limit() {
        let mut expr = "leaf".to_string();
        for i in 0..20 {
            let name = if i % 2 == 0 { "A" } else { "B" };
            expr = format!("${{{name}:-{expr}}}");
        }
        let mut bindings = HashMap::new();
        let mut bound_slots = HashMap::new();
        let local_vars = HashSet::new();
        let mut next_slot = 0;
        let out = substitute_vars(
            &expr,
            &mut bindings,
            &mut bound_slots,
            &local_vars,
            &mut next_slot,
        );
        assert_eq!(out, "__depth_limit_exceeded__");
    }
}
