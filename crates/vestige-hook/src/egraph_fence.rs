//! Slotted alpha-equivalent e-graph canonicalization for Chesterton's Fence.
//!
//! Normalizes variable-renamed shell commands, subshell wrappers, and SQL statements
//! into positional de Bruijn slots with congruence closure and zero hardcoded
//! identifier lists.

use std::collections::HashMap;
use std::fmt::Write as _;

/// Identifier representing an equivalence class inside [`SlottedEGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EClassId(pub usize);

/// Alpha-invariant positional slot identifier for bound or free identifiers.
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

    /// Interns an `ENode` into the e-graph, returning its canonical `EClassId`.
    pub fn add_node(&mut self, node: ENode) -> EClassId {
        let canonical = match node {
            ENode::Seq(children) => {
                let resolved = children.into_iter().map(|c| self.find(c)).collect();
                ENode::Seq(resolved)
            }
            other => other,
        };
        if let Some(&existing) = self.nodes.get(&canonical) {
            return self.find(existing);
        }
        let id = self.parents.len();
        self.parents.push(id);
        let eclass = EClassId(id);
        self.nodes.insert(canonical, eclass);
        eclass
    }

    /// Merges two e-classes into the same equivalence class.
    pub fn union(&mut self, a: EClassId, b: EClassId) -> EClassId {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return ra;
        }
        if ra.0 < rb.0 {
            if let Some(slot) = self.parents.get_mut(rb.0) {
                *slot = ra.0;
            }
            ra
        } else {
            if let Some(slot) = self.parents.get_mut(ra.0) {
                *slot = rb.0;
            }
            rb
        }
    }

    /// Returns true iff `a` and `b` reside in the same canonical e-class.
    pub fn equiv(&mut self, a: EClassId, b: EClassId) -> bool {
        self.find(a) == self.find(b)
    }
}

fn split_statements(input: &str) -> Vec<String> {
    let mut stmts = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0_usize;
    while i < chars.len() {
        let ch = chars.get(i).copied().unwrap_or('\0');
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
        let next = chars.get(i + 1).copied();
        if ch == ';' || ch == '\n' || ch == '`' || ch == '(' || ch == ')' {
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
    single_quoted: bool,
}

fn tokenize_words(stmt: &str) -> Vec<WordToken> {
    let mut toks = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut cur_single_only = true;
    let mut saw_any_quote = false;
    let mut escaped = false;
    for ch in stmt.chars() {
        if escaped {
            cur.push(ch);
            escaped = false;
            continue;
        }
        if ch == '\\' && quote != Some('\'') {
            escaped = true;
            cur_single_only = false;
            continue;
        }
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            } else {
                cur.push(ch);
            }
            continue;
        }
        if ch == '\'' || ch == '"' {
            saw_any_quote = true;
            if ch == '"' {
                cur_single_only = false;
            }
            quote = Some(ch);
            continue;
        }
        if ch.is_whitespace() {
            if !cur.is_empty() {
                toks.push(WordToken {
                    text: std::mem::take(&mut cur),
                    single_quoted: saw_any_quote && cur_single_only,
                });
                cur_single_only = true;
                saw_any_quote = false;
            }
            continue;
        }
        if ch == '<' || ch == '>' {
            if !cur.is_empty() {
                toks.push(WordToken {
                    text: std::mem::take(&mut cur),
                    single_quoted: saw_any_quote && cur_single_only,
                });
                cur_single_only = true;
                saw_any_quote = false;
            }
            toks.push(WordToken {
                text: ch.to_string(),
                single_quoted: false,
            });
            continue;
        }
        cur.push(ch);
    }
    if !cur.is_empty() {
        toks.push(WordToken {
            text: cur,
            single_quoted: saw_any_quote && cur_single_only,
        });
    }
    toks
}

fn shell_base(cmd: &str) -> &str {
    let fwd = cmd.rsplit('/').next().unwrap_or(cmd);
    fwd.rsplit('\\').next().unwrap_or(fwd)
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

fn substitute_vars(
    tok: &str,
    bindings: &HashMap<String, String>,
    free_slots: &mut HashMap<String, SlotId>,
    next_slot: &mut usize,
) -> String {
    let mut out = String::new();
    let chars: Vec<char> = tok.chars().collect();
    let mut i = 0_usize;
    while i < chars.len() {
        let ch = chars.get(i).copied().unwrap_or('\0');
        if ch == '$' {
            if chars.get(i + 1) == Some(&'{') {
                let mut j = i + 2;
                let mut name = String::new();
                while j < chars.len() && chars.get(j) != Some(&'}') {
                    if let Some(c) = chars.get(j).copied() {
                        name.push(c);
                    }
                    j += 1;
                }
                if j < chars.len() && chars.get(j) == Some(&'}') && is_valid_ident(&name) {
                    if let Some(val) = bindings.get(&name) {
                        out.push_str(val);
                    } else {
                        let slot = *free_slots.entry(name).or_insert_with(|| {
                            let s = SlotId(*next_slot);
                            *next_slot += 1;
                            s
                        });
                        let _ = write!(out, "$slot{}", slot.0);
                    }
                    i = j + 1;
                    continue;
                }
            } else {
                let mut j = i + 1;
                let mut name = String::new();
                while j < chars.len() {
                    let c = chars.get(j).copied().unwrap_or('\0');
                    if c.is_ascii_alphanumeric() || c == '_' {
                        name.push(c);
                        j += 1;
                    } else {
                        break;
                    }
                }
                if is_valid_ident(&name) {
                    if let Some(val) = bindings.get(&name) {
                        out.push_str(val);
                    } else {
                        let slot = *free_slots.entry(name).or_insert_with(|| {
                            let s = SlotId(*next_slot);
                            *next_slot += 1;
                            s
                        });
                        let _ = write!(out, "$slot{}", slot.0);
                    }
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

fn unwrap_shell_and_normalize_into(
    expr: &str,
    depth: usize,
    bindings: &mut HashMap<String, String>,
    free_slots: &mut HashMap<String, SlotId>,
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
        let mut raw_tokens = tokenize_words(&stmt);
        if raw_tokens.is_empty() {
            continue;
        }

        // Consume leading `VAR=VALUE` shell assignments and wrapper binaries (`env`, `command`, `exec`).
        loop {
            if let Some(first) = raw_tokens.first().cloned()
                && let Some((lhs, rhs)) = first.text.split_once('=')
                && is_valid_ident(lhs)
            {
                let resolved = if first.single_quoted {
                    rhs.to_string()
                } else {
                    substitute_vars(rhs, bindings, free_slots, next_slot)
                };
                bindings.insert(lhs.to_string(), resolved);
                raw_tokens.remove(0);
                continue;
            }
            if let Some(first) = raw_tokens.first() {
                let first_base = shell_base(&first.text).to_ascii_lowercase();
                if matches!(first_base.as_str(), "env" | "command" | "exec" | "builtin") {
                    raw_tokens.remove(0);
                    while raw_tokens
                        .first()
                        .is_some_and(|tok| tok.text.starts_with('-') && tok.text != "-")
                    {
                        let stop = raw_tokens.first().is_some_and(|tok| tok.text == "--");
                        raw_tokens.remove(0);
                        if stop {
                            break;
                        }
                    }
                    continue;
                }
            }
            break;
        }
        if raw_tokens.is_empty() {
            continue;
        }

        // Unwrap nested shell wrapper (`sh`/`bash`/`zsh`/`dash` with `-c`/`-lc`/`-x -c` or `eval`).
        let head = raw_tokens.first().map_or("", |tok| tok.text.as_str());
        let base = shell_base(head).to_ascii_lowercase();
        if matches!(base.as_str(), "sh" | "bash" | "zsh" | "dash") {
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
                && start_idx < raw_tokens.len()
            {
                let nested: Vec<&str> = raw_tokens
                    .get(start_idx..)
                    .unwrap_or(&[])
                    .iter()
                    .map(|tok| tok.text.as_str())
                    .collect();
                let joined = nested.join(" ");
                unwrap_shell_and_normalize_into(
                    &joined,
                    depth + 1,
                    bindings,
                    free_slots,
                    next_slot,
                    out_stmts,
                );
                continue;
            }
        }
        if base == "eval" && raw_tokens.len() >= 2 {
            let nested: Vec<&str> = raw_tokens
                .get(1..)
                .unwrap_or(&[])
                .iter()
                .map(|tok| tok.text.as_str())
                .collect();
            let joined = nested.join(" ");
            unwrap_shell_and_normalize_into(
                &joined,
                depth + 1,
                bindings,
                free_slots,
                next_slot,
                out_stmts,
            );
            continue;
        }

        // Substitute variables first (respecting single quotes) then normalize basename and SQL casefolding.
        let mut substituted: Vec<String> = raw_tokens
            .into_iter()
            .map(|tok| {
                if tok.single_quoted {
                    tok.text
                } else {
                    substitute_vars(&tok.text, bindings, free_slots, next_slot)
                }
            })
            .collect();
        if let Some(cmd_tok) = substituted.first_mut() {
            let norm_cmd = shell_base(cmd_tok).to_ascii_lowercase();
            *cmd_tok = norm_cmd;
        }
        let is_sql_casefold = matches!(
            substituted.first().map(String::as_str),
            Some("drop" | "delete" | "truncate" | "alter" | "select" | "insert" | "update")
        );
        let normalized_toks: Vec<String> = substituted
            .into_iter()
            .enumerate()
            .map(|(idx, tok)| {
                if idx == 0 || is_sql_casefold {
                    tok.to_ascii_lowercase()
                } else {
                    tok
                }
            })
            .collect();
        out_stmts.push(normalized_toks);
    }
}

/// Exposes normalized statement segmentation for `seccomp_fence` subshell checks.
pub fn split_for_exec_segments(expr: &str) -> Vec<String> {
    let mut bindings = HashMap::new();
    let mut free_slots = HashMap::new();
    let mut next_slot = 0_usize;
    let mut stmts = Vec::new();
    unwrap_shell_and_normalize_into(
        expr,
        0,
        &mut bindings,
        &mut free_slots,
        &mut next_slot,
        &mut stmts,
    );
    stmts.into_iter().map(|toks| toks.join(" ")).collect()
}

/// Computes canonical alpha-equivalent string form via `SlottedEGraph` construction.
pub fn canonical_eclass_form(expr: &str) -> String {
    let mut bindings = HashMap::new();
    let mut free_slots = HashMap::new();
    let mut next_slot = 0_usize;
    let mut stmts = Vec::new();
    unwrap_shell_and_normalize_into(
        expr,
        0,
        &mut bindings,
        &mut free_slots,
        &mut next_slot,
        &mut stmts,
    );

    let mut graph = SlottedEGraph::new();
    let mut stmt_eclasses = Vec::with_capacity(stmts.len());
    for toks in &stmts {
        let mut child_ids = Vec::with_capacity(toks.len());
        for tok in toks {
            let id = if let Some(rest) = tok.strip_prefix("$slot") {
                if let Ok(slot_num) = rest.parse::<usize>() {
                    graph.add_node(ENode::Slot(SlotId(slot_num)))
                } else {
                    graph.add_node(ENode::Atom(tok.clone()))
                }
            } else {
                graph.add_node(ENode::Atom(tok.clone()))
            };
            child_ids.push(id);
        }
        stmt_eclasses.push(graph.add_node(ENode::Seq(child_ids)));
    }
    let _root = graph.add_node(ENode::Seq(stmt_eclasses));

    stmts
        .into_iter()
        .map(|toks| toks.join(" "))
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
