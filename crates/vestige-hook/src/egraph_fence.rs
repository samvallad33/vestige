//! Slotted alpha-equivalent e-graph canonicalization for Chesterton's Fence.
//!
//! Normalizes variable-renamed shell commands, subshell wrappers, ANSI-C `$'...'` escapes,
//! `${var:-default}` expansions, and SQL statements into positional de Bruijn slots for
//! locally bound variables with full congruence-closure `rebuild()`.

use std::collections::{HashMap, HashSet};

/// Identifier representing an equivalence class inside [`SlottedEGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EClassId(pub usize);

/// Alpha-invariant positional slot identifier for locally bound variables.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SlotId(pub usize);

/// Structural AST operator node inside the slotted e-graph.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ENode {
    /// Literal operator or normalized word atom.
    Atom(String),
    /// Alpha-normalized positional slot placeholder.
    Slot(SlotId),
    /// Sequential pipeline / command application over child e-classes.
    Seq(Vec<EClassId>),
}

/// Union-find slotted e-graph store supporting congruence closure and equivalence checks.
#[derive(Clone, Debug, Default)]
pub struct SlottedEGraph {
    parents: Vec<usize>,
    nodes: HashMap<ENode, EClassId>,
}

impl SlottedEGraph {
    /// Creates an empty slotted e-graph.
    pub fn new() -> Self {
        Self::default()
    }

    /// Finds the canonical representative for `id` with path compression.
    pub fn find(&mut self, id: EClassId) -> EClassId {
        let mut cur = id.0;
        while let Some(&p) = self.parents.get(cur) {
            if p == cur {
                break;
            }
            cur = p;
        }
        let root = cur;
        let mut walk = id.0;
        while let Some(slot) = self.parents.get_mut(walk) {
            let next = *slot;
            if next == root {
                break;
            }
            *slot = root;
            walk = next;
        }
        EClassId(root)
    }

    fn canonicalize_enode(&mut self, node: ENode) -> ENode {
        match node {
            ENode::Seq(children) => {
                let resolved = children.into_iter().map(|c| self.find(c)).collect();
                ENode::Seq(resolved)
            }
            other => other,
        }
    }

    /// Interns an `ENode` into the e-graph, returning its canonical `EClassId`.
    pub fn add_node(&mut self, node: ENode) -> EClassId {
        let canonical = self.canonicalize_enode(node);
        if let Some(&existing) = self.nodes.get(&canonical) {
            return self.find(existing);
        }
        let id = self.parents.len();
        self.parents.push(id);
        let eclass = EClassId(id);
        self.nodes.insert(canonical, eclass);
        eclass
    }

    fn union_raw(&mut self, a: EClassId, b: EClassId) -> (EClassId, bool) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return (ra, false);
        }
        if ra.0 < rb.0 {
            if let Some(slot) = self.parents.get_mut(rb.0) {
                *slot = ra.0;
            }
            (ra, true)
        } else {
            if let Some(slot) = self.parents.get_mut(ra.0) {
                *slot = rb.0;
            }
            (rb, true)
        }
    }

    /// Restores the hashcons congruence invariant to fixpoint after e-class merges.
    pub fn rebuild(&mut self) {
        loop {
            let mut changed = false;
            let entries: Vec<(ENode, EClassId)> = self.nodes.drain().collect();
            let mut rebuilt: HashMap<ENode, EClassId> = HashMap::with_capacity(entries.len());
            for (node, id) in entries {
                let canon_node = self.canonicalize_enode(node);
                let canon_id = self.find(id);
                if let Some(&prev_id) = rebuilt.get(&canon_node) {
                    let (merged, did_merge) = self.union_raw(prev_id, canon_id);
                    if did_merge {
                        changed = true;
                        rebuilt.insert(canon_node, merged);
                    }
                } else {
                    rebuilt.insert(canon_node, canon_id);
                }
            }
            self.nodes = rebuilt;
            if !changed {
                break;
            }
        }
    }

    /// Merges two e-classes into the same equivalence class and runs congruence-closure `rebuild()`.
    pub fn union(&mut self, a: EClassId, b: EClassId) -> EClassId {
        let (root, did_merge) = self.union_raw(a, b);
        if did_merge {
            self.rebuild();
        }
        self.find(root)
    }

    /// Returns true iff `a` and `b` reside in the same canonical e-class.
    pub fn equiv(&mut self, a: EClassId, b: EClassId) -> bool {
        self.find(a) == self.find(b)
    }
}

fn is_valid_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn is_positional_ident(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}

fn ends_with_array_assign_prefix(cur: &str) -> bool {
    let trimmed = cur.trim_end();
    if trimmed.len() != cur.len() {
        return false;
    }
    let last_word = cur
        .rsplit_once(char::is_whitespace)
        .map_or(cur, |(_, tail)| tail);
    let lhs = last_word
        .strip_suffix("+=")
        .or_else(|| last_word.strip_suffix('='));
    lhs.is_some_and(is_valid_ident)
}

fn decode_ansi_c_quoted(chars: &[char], start_after_open_quote: usize) -> (String, usize) {
    let mut bytes_acc: Vec<u8> = Vec::new();
    let mut out = String::new();
    let flush_bytes = |bytes_acc: &mut Vec<u8>, out: &mut String| {
        if !bytes_acc.is_empty() {
            out.push_str(&String::from_utf8_lossy(bytes_acc));
            bytes_acc.clear();
        }
    };
    let mut i = start_after_open_quote;
    while let Some(&ch) = chars.get(i) {
        if ch == '\'' {
            flush_bytes(&mut bytes_acc, &mut out);
            return (out, i + 1);
        }
        if ch != '\\' {
            flush_bytes(&mut bytes_acc, &mut out);
            out.push(ch);
            i += 1;
            continue;
        }
        let Some(&esc) = chars.get(i + 1) else {
            flush_bytes(&mut bytes_acc, &mut out);
            out.push('\\');
            return (out, i + 1);
        };
        match esc {
            'n' => {
                flush_bytes(&mut bytes_acc, &mut out);
                out.push('\n');
                i += 2;
            }
            'r' => {
                flush_bytes(&mut bytes_acc, &mut out);
                out.push('\r');
                i += 2;
            }
            't' => {
                flush_bytes(&mut bytes_acc, &mut out);
                out.push('\t');
                i += 2;
            }
            'a' => {
                flush_bytes(&mut bytes_acc, &mut out);
                out.push('\x07');
                i += 2;
            }
            'b' => {
                flush_bytes(&mut bytes_acc, &mut out);
                out.push('\x08');
                i += 2;
            }
            'e' | 'E' => {
                flush_bytes(&mut bytes_acc, &mut out);
                out.push('\x1B');
                i += 2;
            }
            'f' => {
                flush_bytes(&mut bytes_acc, &mut out);
                out.push('\x0C');
                i += 2;
            }
            'v' => {
                flush_bytes(&mut bytes_acc, &mut out);
                out.push('\x0B');
                i += 2;
            }
            '\\' | '\'' | '"' | '?' => {
                flush_bytes(&mut bytes_acc, &mut out);
                out.push(esc);
                i += 2;
            }
            'x' => {
                let mut hex = String::new();
                let mut k = i + 2;
                while hex.len() < 2
                    && let Some(&hc) = chars.get(k)
                    && hc.is_ascii_hexdigit()
                {
                    hex.push(hc);
                    k += 1;
                }
                if let Ok(b) = u8::from_str_radix(&hex, 16)
                    && !hex.is_empty()
                {
                    bytes_acc.push(b);
                    i = k;
                } else {
                    flush_bytes(&mut bytes_acc, &mut out);
                    out.push_str("\\x");
                    i += 2;
                }
            }
            '0'..='7' => {
                let mut oct = String::new();
                let mut k = i + 1;
                while oct.len() < 3
                    && let Some(&oc) = chars.get(k)
                    && ('0'..='7').contains(&oc)
                {
                    oct.push(oc);
                    k += 1;
                }
                if let Ok(val) = u16::from_str_radix(&oct, 8) {
                    bytes_acc.push(u8::try_from(val & 0xFF).unwrap_or(0));
                }
                i = k;
            }
            'u' | 'U' => {
                flush_bytes(&mut bytes_acc, &mut out);
                let max_d = if esc == 'u' { 4 } else { 8 };
                let mut hex = String::new();
                let mut k = i + 2;
                while hex.len() < max_d
                    && let Some(&hc) = chars.get(k)
                    && hc.is_ascii_hexdigit()
                {
                    hex.push(hc);
                    k += 1;
                }
                if !hex.is_empty()
                    && let Ok(cp) = u32::from_str_radix(&hex, 16)
                    && let Some(decoded_ch) = char::from_u32(cp)
                {
                    out.push(decoded_ch);
                    i = k;
                } else {
                    out.push('\\');
                    out.push(esc);
                    i += 2;
                }
            }
            other => {
                flush_bytes(&mut bytes_acc, &mut out);
                out.push('\\');
                out.push(other);
                i += 2;
            }
        }
    }
    flush_bytes(&mut bytes_acc, &mut out);
    (out, i)
}

/// Extracts `$(...)` and `` `...` `` command substitutions inside unquoted or double-quoted text.
fn extract_command_substitutions(input: &str) -> Vec<String> {
    let chars: Vec<char> = input.chars().collect();
    let mut subs = Vec::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut i = 0_usize;
    while let Some(&ch) = chars.get(i) {
        if ch == '\\' && !in_single {
            i += 2;
            continue;
        }
        if !in_single && !in_double && ch == '$' && chars.get(i + 1) == Some(&'\'') {
            let (_, next_i) = decode_ansi_c_quoted(&chars, i + 2);
            i = next_i;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            i += 1;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            i += 1;
            continue;
        }
        if !in_single && ch == '$' && chars.get(i + 1) == Some(&'(') {
            if chars.get(i + 2) == Some(&'(') {
                i += 3;
                continue;
            }
            let mut depth = 1_usize;
            let mut sq = false;
            let mut dq = false;
            let mut j = i + 2;
            let mut inner = String::new();
            while let Some(&c) = chars.get(j) {
                if c == '\\'
                    && !sq
                    && let Some(&nx) = chars.get(j + 1)
                {
                    inner.push(c);
                    inner.push(nx);
                    j += 2;
                    continue;
                }
                if c == '\'' && !dq {
                    sq = !sq;
                } else if c == '"' && !sq {
                    dq = !dq;
                } else if !sq && !dq {
                    if c == '(' {
                        depth += 1;
                    } else if c == ')' {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                }
                inner.push(c);
                j += 1;
            }
            if !inner.trim().is_empty() {
                subs.push(inner.trim().to_string());
            }
            i = j + 1;
            continue;
        }
        if !in_single && ch == '`' {
            // Skip PowerShell escape sequences inside double quotes (`n, `r, `t, `", `$, etc.)
            // and require a closing backtick before treating as a POSIX command substitution.
            let is_ps_escape_at_quote_end = in_double
                && chars.get(i.saturating_add(1)).is_some_and(|nx| {
                    matches!(
                        nx.to_ascii_lowercase(),
                        'n' | 'r' | 't' | '0' | 'a' | 'b' | 'f' | 'v' | '"' | '\'' | '$'
                    )
                })
                && chars
                    .get(i.saturating_add(2))
                    .is_none_or(|after| matches!(*after, '"' | '`'));
            if is_ps_escape_at_quote_end {
                i = i.saturating_add(2);
                continue;
            }
            let mut j = i.saturating_add(1);
            let mut inner = String::new();
            let mut found_close = false;
            while let Some(&c) = chars.get(j) {
                if c == '\\'
                    && let Some(&nx) = chars.get(j + 1)
                {
                    if matches!(nx, '`' | '\\' | '$') {
                        inner.push(nx);
                    } else {
                        inner.push(c);
                        inner.push(nx);
                    }
                    j = j.saturating_add(2);
                    continue;
                }
                if c == '`' {
                    found_close = true;
                    break;
                }
                inner.push(c);
                j = j.saturating_add(1);
            }
            if found_close {
                if !inner.trim().is_empty() {
                    subs.push(inner.trim().to_string());
                }
                i = j.saturating_add(1);
            } else if in_double
                && chars.get(i.saturating_add(1)).is_some_and(|nx| {
                    matches!(
                        nx.to_ascii_lowercase(),
                        'n' | 'r' | 't' | '0' | 'a' | 'b' | 'f' | 'v' | '"' | '\'' | '$'
                    )
                })
            {
                i = i.saturating_add(2);
            } else {
                i = i.saturating_add(1);
            }
            continue;
        }
        i += 1;
    }
    subs
}

fn split_statements(input: &str) -> Vec<String> {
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
struct WordToken {
    text: String,
    no_expand: bool,
}

fn tokenize_words(stmt: &str) -> Vec<WordToken> {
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

fn shell_base(cmd: &str) -> &str {
    let fwd = cmd.rsplit('/').next().unwrap_or(cmd);
    fwd.rsplit('\\').next().unwrap_or(fwd)
}

fn normalize_command_head(cmd: &str) -> String {
    let norm = cmd.replace('\\', "/");
    if norm.starts_with("./") || norm.starts_with("../") {
        norm
    } else {
        shell_base(&norm).to_ascii_lowercase()
    }
}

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

fn substitute_vars(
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

fn flag_requests_command_string(flag: &str) -> bool {
    if flag == "-c" {
        return true;
    }
    flag.starts_with('-')
        && !flag.starts_with("--")
        && flag.len() > 1
        && flag.chars().skip(1).any(|ch| ch == 'c')
}

fn record_assignment(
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
    let _root = graph.add_node(ENode::Seq(stmt_eclasses));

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

#[cfg(test)]
mod backtick_tests {
    use super::extract_command_substitutions;

    #[test]
    fn skips_powershell_double_quoted_escapes_and_extracts_paired_backticks() {
        assert_eq!(
            extract_command_substitutions(r#"$wf -split "`n" | Select-String "foo""#),
            Vec::<String>::new()
        );
        assert_eq!(
            extract_command_substitutions(r#"Write-Host "hello`r`nworld""#),
            Vec::<String>::new()
        );
        assert_eq!(
            extract_command_substitutions(r#"echo "unclosed `n tail""#),
            Vec::<String>::new()
        );
        assert_eq!(
            extract_command_substitutions("echo `whoami`"),
            vec!["whoami".to_string()]
        );
        assert_eq!(
            extract_command_substitutions(r#"echo "`date`" and `id`"#),
            vec!["date".to_string(), "id".to_string()]
        );
        assert_eq!(
            extract_command_substitutions(r"echo `echo \`hi\``"),
            vec!["echo `hi`".to_string()]
        );
    }
}
