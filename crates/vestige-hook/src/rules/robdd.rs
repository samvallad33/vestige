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
const TERMINAL_VAR: u32 = u32::MAX;
const MAX_APPLY_DEPTH: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct BddNode {
    var: u32,
    low: BddId,
    high: BddId,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BddError {
    InvalidId(BddId),
    InvalidVarOrdering { var: u32, child_var: u32 },
    DepthLimitExceeded { depth: usize },
    UnknownOp(u8),
}

impl std::fmt::Display for BddError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidId(id) => write!(f, "ROBDD invalid node id {id}"),
            Self::InvalidVarOrdering { var, child_var } => {
                write!(f, "ROBDD variable ordering violation: {var} >= {child_var}")
            }
            Self::DepthLimitExceeded { depth } => {
                write!(f, "ROBDD apply depth limit exceeded at {depth}")
            }
            Self::UnknownOp(op) => write!(f, "ROBDD unknown op {op}"),
        }
    }
}

impl std::error::Error for BddError {}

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
            var: TERMINAL_VAR,
            low: FALSE_BDD,
            high: FALSE_BDD,
        };
        let true_node = BddNode {
            var: TERMINAL_VAR,
            low: TRUE_BDD,
            high: TRUE_BDD,
        };
        Self {
            nodes: vec![false_node, true_node],
            unique: HashMap::new(),
            apply_cache: HashMap::new(),
        }
    }

    fn node_var(&self, id: BddId) -> u32 {
        self.nodes.get(id).map_or(TERMINAL_VAR, |n| n.var)
    }

    fn valid_id(&self, id: BddId) -> bool {
        id < self.nodes.len()
    }

    /// Checked canonical `mk` constructor returning `Err(BddError)` on invalid IDs or ordering.
    pub fn try_mk(&mut self, var: u16, low: BddId, high: BddId) -> Result<BddId, BddError> {
        self.mk_raw(u32::from(var), low, high)
    }

    /// Canonical `mk` constructor collapsing redundant tests (`low == high`), validating bounds
    /// and strict variable ordering, and deduplicating isomorphic nodes.
    pub fn mk(&mut self, var: u16, low: BddId, high: BddId) -> BddId {
        match self.try_mk(var, low, high) {
            Ok(id) => id,
            Err(err) => {
                eprintln!("vestige-hook: {err}");
                FALSE_BDD
            }
        }
    }

    fn mk_raw(&mut self, var: u32, low: BddId, high: BddId) -> Result<BddId, BddError> {
        if !self.valid_id(low) {
            return Err(BddError::InvalidId(low));
        }
        if !self.valid_id(high) {
            return Err(BddError::InvalidId(high));
        }
        if var == TERMINAL_VAR {
            return Err(BddError::InvalidVarOrdering {
                var,
                child_var: TERMINAL_VAR,
            });
        }
        if low == high {
            return Ok(low);
        }
        let low_var = self.node_var(low);
        if var >= low_var {
            return Err(BddError::InvalidVarOrdering {
                var,
                child_var: low_var,
            });
        }
        let high_var = self.node_var(high);
        if var >= high_var {
            return Err(BddError::InvalidVarOrdering {
                var,
                child_var: high_var,
            });
        }
        let node = BddNode { var, low, high };
        if let Some(&existing) = self.unique.get(&node) {
            return Ok(existing);
        }
        let id = self.nodes.len();
        self.nodes.push(node);
        self.unique.insert(node, id);
        Ok(id)
    }

    /// Checked literal constructor returning `Err(BddError)` on invalid ordering.
    pub fn try_var(&mut self, var: u16) -> Result<BddId, BddError> {
        self.mk_raw(u32::from(var), FALSE_BDD, TRUE_BDD)
    }

    /// Constructs positive literal atom `x_var` for all 16-bit indices without aliasing.
    pub fn var(&mut self, var: u16) -> BddId {
        match self.try_var(var) {
            Ok(id) => id,
            Err(err) => {
                eprintln!("vestige-hook: {err}");
                FALSE_BDD
            }
        }
    }

    /// Checked logical negation (`!a`).
    pub fn try_not(&mut self, a: BddId) -> Result<BddId, BddError> {
        if !self.valid_id(a) {
            return Err(BddError::InvalidId(a));
        }
        self.apply_op(OP_XOR, a, TRUE_BDD, 0)
    }

    /// Logical negation (`!a`) evaluated via canonical `XOR(a, TRUE)`.
    pub fn not(&mut self, a: BddId) -> BddId {
        match self.try_not(a) {
            Ok(id) => id,
            Err(err) => {
                eprintln!("vestige-hook: {err}");
                FALSE_BDD
            }
        }
    }

    /// Checked logical conjunction (`a && b`).
    pub fn try_and(&mut self, a: BddId, b: BddId) -> Result<BddId, BddError> {
        self.apply_op(OP_AND, a, b, 0)
    }

    /// Logical conjunction (`a && b`).
    pub fn and(&mut self, a: BddId, b: BddId) -> BddId {
        match self.try_and(a, b) {
            Ok(id) => id,
            Err(err) => {
                eprintln!("vestige-hook: {err}");
                FALSE_BDD
            }
        }
    }

    /// Checked logical disjunction (`a || b`).
    pub fn try_or(&mut self, a: BddId, b: BddId) -> Result<BddId, BddError> {
        self.apply_op(OP_OR, a, b, 0)
    }

    /// Logical disjunction (`a || b`).
    pub fn or(&mut self, a: BddId, b: BddId) -> BddId {
        match self.try_or(a, b) {
            Ok(id) => id,
            Err(err) => {
                eprintln!("vestige-hook: {err}");
                FALSE_BDD
            }
        }
    }

    /// Checked material implication (`a -> b`).
    pub fn try_implies(&mut self, a: BddId, b: BddId) -> Result<BddId, BddError> {
        if !self.valid_id(a) {
            return Err(BddError::InvalidId(a));
        }
        if !self.valid_id(b) {
            return Err(BddError::InvalidId(b));
        }
        let neg_a = self.try_not(a)?;
        self.try_or(neg_a, b)
    }

    /// Material implication (`a -> b`, equivalent to `!a || b`).
    pub fn implies(&mut self, a: BddId, b: BddId) -> BddId {
        match self.try_implies(a, b) {
            Ok(id) => id,
            Err(err) => {
                eprintln!("vestige-hook: {err}");
                FALSE_BDD
            }
        }
    }

    fn apply_op(&mut self, op: u8, a: BddId, b: BddId, depth: usize) -> Result<BddId, BddError> {
        if !self.valid_id(a) {
            return Err(BddError::InvalidId(a));
        }
        if !self.valid_id(b) {
            return Err(BddError::InvalidId(b));
        }
        if depth >= MAX_APPLY_DEPTH {
            return Err(BddError::DepthLimitExceeded { depth });
        }
        match op {
            OP_AND => {
                if a == FALSE_BDD || b == FALSE_BDD {
                    return Ok(FALSE_BDD);
                }
                if a == TRUE_BDD {
                    return Ok(b);
                }
                if b == TRUE_BDD {
                    return Ok(a);
                }
                if a == b {
                    return Ok(a);
                }
            }
            OP_OR => {
                if a == TRUE_BDD || b == TRUE_BDD {
                    return Ok(TRUE_BDD);
                }
                if a == FALSE_BDD {
                    return Ok(b);
                }
                if b == FALSE_BDD {
                    return Ok(a);
                }
                if a == b {
                    return Ok(a);
                }
            }
            OP_XOR => {
                if a == b {
                    return Ok(FALSE_BDD);
                }
                if a == FALSE_BDD {
                    return Ok(b);
                }
                if b == FALSE_BDD {
                    return Ok(a);
                }
            }
            _ => return Err(BddError::UnknownOp(op)),
        }

        let cache_key = (op, a.min(b), a.max(b));
        if let Some(&cached) = self.apply_cache.get(&cache_key) {
            return Ok(cached);
        }

        let va = self.node_var(a);
        let vb = self.node_var(b);
        let top = va.min(vb);
        if top == TERMINAL_VAR {
            let res = match op {
                OP_AND => usize::from(a == TRUE_BDD && b == TRUE_BDD),
                OP_OR => usize::from(a == TRUE_BDD || b == TRUE_BDD),
                OP_XOR => usize::from(a != b),
                _ => return Err(BddError::UnknownOp(op)),
            };
            return Ok(res);
        }

        let (a_low, a_high) = if va == top {
            let node = self.nodes.get(a).copied().unwrap_or(BddNode {
                var: TERMINAL_VAR,
                low: a,
                high: a,
            });
            (node.low, node.high)
        } else {
            (a, a)
        };
        let (b_low, b_high) = if vb == top {
            let node = self.nodes.get(b).copied().unwrap_or(BddNode {
                var: TERMINAL_VAR,
                low: b,
                high: b,
            });
            (node.low, node.high)
        } else {
            (b, b)
        };

        let low = self.apply_op(op, a_low, b_low, depth + 1)?;
        let high = self.apply_op(op, a_high, b_high, depth + 1)?;
        let out = self.mk_raw(top, low, high)?;
        self.apply_cache.insert(cache_key, out);
        Ok(out)
    }

    /// True iff `a` is a valid BDD handle with at least one satisfying variable assignment (O(1) on canonical ROBDD!).
    pub fn is_satisfiable(&self, a: BddId) -> bool {
        self.valid_id(a) && a != FALSE_BDD
    }

    /// True iff `a` holds under all assignments (O(1) on canonical ROBDD!).
    pub fn is_tautology(&self, a: BddId) -> bool {
        self.valid_id(a) && a == TRUE_BDD
    }

    /// Checked conflict check returning `Err(BddError)` on depth overflow or invalid handles.
    pub fn try_rules_conflict(
        &mut self,
        allow_bdd: BddId,
        deny_bdd: BddId,
    ) -> Result<bool, BddError> {
        let conj = self.try_and(allow_bdd, deny_bdd)?;
        Ok(self.is_satisfiable(conj))
    }

    /// Exact proof checking whether an ALLOW policy rule conflicts with a DENY policy rule.
    pub fn rules_conflict(&mut self, allow_bdd: BddId, deny_bdd: BddId) -> bool {
        match self.try_rules_conflict(allow_bdd, deny_bdd) {
            Ok(conflict) => conflict,
            Err(err) => {
                eprintln!("vestige-hook: {err}");
                true
            }
        }
    }

    /// Checked subsumption check returning `Err(BddError)` on depth overflow or invalid handles.
    pub fn try_rule_subsumes(&mut self, general: BddId, specific: BddId) -> Result<bool, BddError> {
        let imp = self.try_implies(specific, general)?;
        Ok(self.is_tautology(imp))
    }

    /// Exact tautology check proving whether `general` subsumes `specific` (`specific -> general`).
    pub fn rule_subsumes(&mut self, general: BddId, specific: BddId) -> bool {
        match self.try_rule_subsumes(general, specific) {
            Ok(subsumed) => subsumed,
            Err(err) => {
                eprintln!("vestige-hook: {err}");
                false
            }
        }
    }
}
