//! Slotted alpha-equivalent e-graph canonicalization for Chesterton's Fence.
//!
//! Normalizes variable-renamed shell commands, subshell wrappers, ANSI-C `$'...'` escapes,
//! `${var:-default}` expansions, and SQL statements into positional de Bruijn slots for
//! locally bound variables with full congruence-closure `rebuild()`.

mod normalize;
mod quoting;
mod tokenize;
mod vars;

use std::collections::HashMap;

pub use normalize::{
    canonical_eclass_form, canonical_eclass_hash, split_for_exec_segments,
    split_for_exec_token_lists,
};
#[cfg(test)]
use quoting::extract_command_substitutions;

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
            extract_command_substitutions(r#"echo "`rm foo`""#),
            vec!["rm foo".to_string()]
        );
        assert_eq!(
            extract_command_substitutions("echo `n`"),
            vec!["n".to_string()]
        );
        assert_eq!(
            extract_command_substitutions(r"echo `echo \`hi\``"),
            vec!["echo `hi`".to_string()]
        );
    }
}
