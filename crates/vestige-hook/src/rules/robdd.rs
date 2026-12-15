//! Canonical Reduced Ordered Binary Decision Diagram (`ROBDD`) solver for proving
//! rule consistency, subsumption, and exact ALLOW vs. DENY conflict witnesses at compile time.

use std::collections::HashMap;

/// Handle indexing a canonical BDD node inside [`Robdd`].
pub type BddId = usize;

/// Constant false (`bottom`) BDD terminal.
pub const FALSE_BDD: BddId = 0;

/// Constant true (`top`) BDD terminal.
pub const TRUE_BDD: BddId = 1;

const OP_AND: u8 = 0;
const OP_OR: u8 = 1;
const OP_XOR: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct BddNode {
    var: u16,
    low: BddId,
    high: BddId,
}

/// Hash-consed canonical `ROBDD` manager enforcing variable ordering and zero redundant nodes.
#[derive(Clone, Debug)]
pub struct Robdd {
    nodes: Vec<BddNode>,
    unique: HashMap<BddNode, BddId>,
    apply_cache: HashMap<(u8, BddId, BddId), BddId>,
}

impl Default for Robdd {
    fn default() -> Self {
        Self::new()
    }
}

impl Robdd {
    /// Initializes canonical `ROBDD` with fixed terminal indices `0 = FALSE` and `1 = TRUE`.
    pub fn new() -> Self {
        let false_node = BddNode {
            var: u16::MAX,
            low: FALSE_BDD,
            high: FALSE_BDD,
        };
        let true_node = BddNode {
            var: u16::MAX,
            low: TRUE_BDD,
            high: TRUE_BDD,
        };
        Self {
            nodes: vec![false_node, true_node],
            unique: HashMap::new(),
            apply_cache: HashMap::new(),
        }
    }

    fn node_var(&self, id: BddId) -> u16 {
        self.nodes.get(id).map_or(u16::MAX, |n| n.var)
    }

    /// Canonical `mk` constructor collapsing redundant tests (`low == high`) and deduplicating isomorphic nodes.
    pub fn mk(&mut self, var: u16, low: BddId, high: BddId) -> BddId {
        if low == high {
            return low;
        }
        let node = BddNode { var, low, high };
        if let Some(&existing) = self.unique.get(&node) {
            return existing;
        }
        let id = self.nodes.len();
        self.nodes.push(node);
        self.unique.insert(node, id);
        id
    }

    /// Constructs positive literal atom `x_var`.
    pub fn var(&mut self, var: u16) -> BddId {
        let clamped = var.min(u16::MAX - 1);
        self.mk(clamped, FALSE_BDD, TRUE_BDD)
    }

    /// Logical negation (`!a`) evaluated via canonical `XOR(a, TRUE)`.
    pub fn not(&mut self, a: BddId) -> BddId {
        self.apply_op(OP_XOR, a, TRUE_BDD)
    }

    /// Logical conjunction (`a && b`).
    pub fn and(&mut self, a: BddId, b: BddId) -> BddId {
        self.apply_op(OP_AND, a, b)
    }

    /// Logical disjunction (`a || b`).
    pub fn or(&mut self, a: BddId, b: BddId) -> BddId {
        self.apply_op(OP_OR, a, b)
    }

    /// Material implication (`a -> b`, equivalent to `!a || b`).
    pub fn implies(&mut self, a: BddId, b: BddId) -> BddId {
        let neg_a = self.not(a);
        self.or(neg_a, b)
    }

    fn apply_op(&mut self, op: u8, a: BddId, b: BddId) -> BddId {
        match op {
            OP_AND => {
                if a == FALSE_BDD || b == FALSE_BDD {
                    return FALSE_BDD;
                }
                if a == TRUE_BDD {
                    return b;
                }
                if b == TRUE_BDD {
                    return a;
                }
                if a == b {
                    return a;
                }
            }
            OP_OR => {
                if a == TRUE_BDD || b == TRUE_BDD {
                    return TRUE_BDD;
                }
                if a == FALSE_BDD {
                    return b;
                }
                if b == FALSE_BDD {
                    return a;
                }
                if a == b {
                    return a;
                }
            }
            OP_XOR => {
                if a == b {
                    return FALSE_BDD;
                }
                if a == FALSE_BDD {
                    return b;
                }
                if b == FALSE_BDD {
                    return a;
                }
            }
            _ => return FALSE_BDD,
        }

        if let Some(&cached) = self.apply_cache.get(&(op, a, b)) {
            return cached;
        }

        let va = self.node_var(a);
        let vb = self.node_var(b);
        let top = va.min(vb);
        if top == u16::MAX {
            let res = match op {
                OP_AND => usize::from(a == TRUE_BDD && b == TRUE_BDD),
                OP_OR => usize::from(a == TRUE_BDD || b == TRUE_BDD),
                OP_XOR => usize::from(a != b),
                _ => FALSE_BDD,
            };
            return res;
        }

        let (a_low, a_high) = if va == top {
            let node = self.nodes.get(a).copied().unwrap_or(BddNode {
                var: u16::MAX,
                low: a,
                high: a,
            });
            (node.low, node.high)
        } else {
            (a, a)
        };
        let (b_low, b_high) = if vb == top {
            let node = self.nodes.get(b).copied().unwrap_or(BddNode {
                var: u16::MAX,
                low: b,
                high: b,
            });
            (node.low, node.high)
        } else {
            (b, b)
        };

        let low = self.apply_op(op, a_low, b_low);
        let high = self.apply_op(op, a_high, b_high);
        let out = self.mk(top, low, high);
        self.apply_cache.insert((op, a, b), out);
        out
    }

    /// True iff `a` has at least one satisfying variable assignment (O(1) on canonical ROBDD!).
    pub fn is_satisfiable(&self, a: BddId) -> bool {
        a != FALSE_BDD
    }

    /// True iff `a` holds under all assignments (O(1) on canonical ROBDD!).
    pub fn is_tautology(&self, a: BddId) -> bool {
        a == TRUE_BDD
    }

    /// Exact proof checking whether an ALLOW policy rule conflicts with a DENY policy rule.
    pub fn rules_conflict(&mut self, allow_bdd: BddId, deny_bdd: BddId) -> bool {
        let conj = self.and(allow_bdd, deny_bdd);
        self.is_satisfiable(conj)
    }

    /// Exact tautology check proving whether `general` subsumes `specific` (`specific -> general`).
    pub fn rule_subsumes(&mut self, general: BddId, specific: BddId) -> bool {
        let imp = self.implies(specific, general);
        self.is_tautology(imp)
    }
}
