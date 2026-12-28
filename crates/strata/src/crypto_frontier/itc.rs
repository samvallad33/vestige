//! Interval Tree Clocks (`ItcStamp`) for dynamic fork/join causality without central IDs.

/// Interval Tree Clock identity partition tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IdTree {
    /// Unowned sub-interval.
    Zero,
    /// Fully owned sub-interval.
    One,
    /// Partitioned interval `(left, right)`.
    Split(Box<IdTree>, Box<IdTree>),
}

impl IdTree {
    fn norm(self) -> Self {
        match self {
            Self::Split(l, r) => match (*l, *r) {
                (Self::Zero, Self::Zero) => Self::Zero,
                (Self::One, Self::One) => Self::One,
                (ln, rn) => Self::Split(Box::new(ln), Box::new(rn)),
            },
            other => other,
        }
    }

    fn split(self) -> (Self, Self) {
        match self.norm() {
            Self::Zero => (Self::Zero, Self::Zero),
            Self::One => (
                Self::Split(Box::new(Self::One), Box::new(Self::Zero)),
                Self::Split(Box::new(Self::Zero), Box::new(Self::One)),
            ),
            Self::Split(l, r) => match (*l, *r) {
                (Self::Zero, rn) => {
                    let (r1, r2) = rn.split();
                    (
                        Self::Split(Box::new(Self::Zero), Box::new(r1)).norm(),
                        Self::Split(Box::new(Self::Zero), Box::new(r2)).norm(),
                    )
                }
                (ln, Self::Zero) => {
                    let (l1, l2) = ln.split();
                    (
                        Self::Split(Box::new(l1), Box::new(Self::Zero)).norm(),
                        Self::Split(Box::new(l2), Box::new(Self::Zero)).norm(),
                    )
                }
                (ln, rn) => (
                    Self::Split(Box::new(ln), Box::new(Self::Zero)).norm(),
                    Self::Split(Box::new(Self::Zero), Box::new(rn)).norm(),
                ),
            },
        }
    }

    fn sum(self, other: Self) -> Self {
        match (self.norm(), other.norm()) {
            (Self::Zero, r) => r,
            (l, Self::Zero) => l,
            (Self::One, _) | (_, Self::One) => Self::One,
            (Self::Split(l1, r1), Self::Split(l2, r2)) => {
                Self::Split(Box::new(l1.sum(*l2)), Box::new(r1.sum(*r2))).norm()
            }
        }
    }
}

/// Interval Tree Clock logical event-height tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EventTree {
    /// Uniform event scalar at all sub-intervals.
    Leaf(u64),
    /// Base height plus left/right child offset subtrees.
    Node(u64, Box<EventTree>, Box<EventTree>),
}

impl EventTree {
    fn lift(self, delta: u64) -> Self {
        match self {
            Self::Leaf(n) => Self::Leaf(n.saturating_add(delta)),
            Self::Node(n, l, r) => Self::Node(n.saturating_add(delta), l, r),
        }
    }

    fn min_val(&self) -> u64 {
        match self {
            Self::Leaf(n) => *n,
            Self::Node(n, l, r) => n.saturating_add(l.min_val().min(r.min_val())),
        }
    }

    fn max_val(&self) -> u64 {
        match self {
            Self::Leaf(n) => *n,
            Self::Node(n, l, r) => n.saturating_add(l.max_val().max(r.max_val())),
        }
    }

    fn norm(self) -> Self {
        match self {
            Self::Leaf(val) => Self::Leaf(val),
            Self::Node(base, left, right) => match (left.norm(), right.norm()) {
                (Self::Leaf(left_leaf), Self::Leaf(right_leaf)) if left_leaf == right_leaf => {
                    Self::Leaf(base.saturating_add(left_leaf))
                }
                (left_norm, right_norm) => {
                    let min_child = left_norm.min_val().min(right_norm.min_val());
                    Self::Node(
                        base.saturating_add(min_child),
                        Box::new(left_norm.sink(min_child)),
                        Box::new(right_norm.sink(min_child)),
                    )
                }
            },
        }
    }

    fn sink(self, delta: u64) -> Self {
        match self {
            Self::Leaf(n) => Self::Leaf(n.saturating_sub(delta)),
            Self::Node(n, l, r) => Self::Node(n.saturating_sub(delta), l, r),
        }
    }

    fn leq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Leaf(a), Self::Leaf(b) | Self::Node(b, _, _)) => a <= b,
            (Self::Node(a, l, r), Self::Leaf(b)) => {
                *a <= *b && l.clone().lift(*a).leq(other) && r.clone().lift(*a).leq(other)
            }
            (Self::Node(a, la, ra), Self::Node(b, lb, rb)) => {
                *a <= *b
                    && la.clone().lift(*a).leq(&lb.clone().lift(*b))
                    && ra.clone().lift(*a).leq(&rb.clone().lift(*b))
            }
        }
    }

    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Leaf(a), Self::Leaf(b)) => Self::Leaf(a.max(b)),
            (Self::Leaf(a), Self::Node(b, lb, rb)) => Self::Node(b, lb, rb).join(Self::Node(
                a,
                Box::new(Self::Leaf(0)),
                Box::new(Self::Leaf(0)),
            )),
            (Self::Node(a, la, ra), Self::Leaf(b)) => Self::Node(a, la, ra).join(Self::Node(
                b,
                Box::new(Self::Leaf(0)),
                Box::new(Self::Leaf(0)),
            )),
            (Self::Node(a, la, ra), Self::Node(b, lb, rb)) => {
                if a > b {
                    return Self::Node(b, lb, rb).join(Self::Node(a, la, ra));
                }
                let diff = b.saturating_sub(a);
                let l_joined = la.join(lb.lift(diff));
                let r_joined = ra.join(rb.lift(diff));
                Self::Node(a, Box::new(l_joined), Box::new(r_joined)).norm()
            }
        }
    }

    fn fill(self, id: &IdTree) -> Self {
        match (id, self) {
            (IdTree::Zero, e) => e,
            (IdTree::One, e) => Self::Leaf(e.max_val()),
            (IdTree::Split(_, _), Self::Leaf(n)) => Self::Leaf(n),
            (IdTree::Split(il, ir), Self::Node(n, el, er)) => {
                let fl = el.fill(il);
                let fr = er.fill(ir);
                Self::Node(n, Box::new(fl), Box::new(fr)).norm()
            }
        }
    }

    fn grow(self, id: &IdTree) -> (Self, u64) {
        match (id, self) {
            (IdTree::One, Self::Leaf(n)) => (Self::Leaf(n.saturating_add(1)), 0),
            (IdTree::Zero, e) => (e, u64::MAX / 4),
            (id_tree, Self::Leaf(n)) => {
                let (e_res, cost) =
                    Self::Node(n, Box::new(Self::Leaf(0)), Box::new(Self::Leaf(0))).grow(id_tree);
                (e_res, cost.saturating_add(1))
            }
            (IdTree::Split(il, ir), Self::Node(n, el, er)) => match (il.as_ref(), ir.as_ref()) {
                (IdTree::Zero, _) => {
                    let (er2, c) = er.grow(ir);
                    (Self::Node(n, el, Box::new(er2)).norm(), c.saturating_add(1))
                }
                (_, IdTree::Zero) => {
                    let (el2, c) = el.grow(il);
                    (Self::Node(n, Box::new(el2), er).norm(), c.saturating_add(1))
                }
                _ => {
                    let (el2, cl) = el.clone().grow(il);
                    let (er2, cr) = er.clone().grow(ir);
                    if cl <= cr {
                        (
                            Self::Node(n, Box::new(el2), er).norm(),
                            cl.saturating_add(1),
                        )
                    } else {
                        (
                            Self::Node(n, el, Box::new(er2)).norm(),
                            cr.saturating_add(1),
                        )
                    }
                }
            },
            (IdTree::One, Self::Node(n, el, er)) => {
                let m = el.max_val().max(er.max_val()).saturating_add(1);
                (Self::Leaf(n.saturating_add(m)), 0)
            }
        }
    }
}

/// Interval Tree Clock stamp enabling dynamic fork/join causality without central IDs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ItcStamp {
    /// Ownership partition tree.
    pub id: IdTree,
    /// Causality height tree.
    pub event: EventTree,
}

impl Default for ItcStamp {
    fn default() -> Self {
        Self::seed()
    }
}

impl ItcStamp {
    /// Creates the genesis ITC seed stamp `(One, Leaf(0))`.
    pub fn seed() -> Self {
        Self {
            id: IdTree::One,
            event: EventTree::Leaf(0),
        }
    }

    /// Forks an agent stamp into two independent child stamps sharing causal history.
    pub fn fork(&self) -> (Self, Self) {
        let (id1, id2) = self.id.clone().split();
        (
            Self {
                id: id1,
                event: self.event.clone(),
            },
            Self {
                id: id2,
                event: self.event.clone(),
            },
        )
    }

    /// Advances the local causal clock, returning the updated stamp.
    pub fn event(&self) -> Self {
        let filled = self.event.clone().fill(&self.id);
        let next_event = if filled == self.event {
            self.event.clone().grow(&self.id).0
        } else {
            filled
        };
        Self {
            id: self.id.clone(),
            event: next_event,
        }
    }

    /// Joins two stamps combining both identity partitions and causal histories.
    pub fn join(&self, other: &Self) -> Self {
        Self {
            id: self.id.clone().sum(other.id.clone()),
            event: self.event.clone().join(other.event.clone()),
        }
    }

    /// Returns true if `self` causally precedes or equals `other` (`self <= other`).
    pub fn leq(&self, other: &Self) -> bool {
        self.event.leq(&other.event)
    }

    /// Returns true if neither stamp causally dominates the other.
    pub fn is_concurrent(&self, other: &Self) -> bool {
        !self.leq(other) && !other.leq(self)
    }
}
