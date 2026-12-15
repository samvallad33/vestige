//! Unbiasable causal time and BFT crypto primitives for `strata-crypto`,
//! `strata-passport`, and `strata-mesh`: Interval Tree Clocks (`ItcStamp`),
//! anti-drift Hybrid Logical Clocks (`HlcTimestamp`), checkpointed `BLAKE3`
//! verifiable delay proofs (`HashChainVdfProof`), `PathOramVault`, and `BftEquivocationGuard`.

use std::collections::BTreeMap;

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};

const VDF_STEP_DOMAIN: &[u8] = b"vestige:vdf:step:v1";
const VDF_PROOF_DOMAIN: &[u8] = b"vestige:vdf:proof:v1";
const BFT_ROOT_DOMAIN: &[u8] = b"vestige:bft:root:v1";
const MAX_VDF_STEPS: u64 = 1_000_000;

/// Errors returned by `crypto_frontier` clocks, VDF verifiers, and BFT guards.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CryptoFrontierError {
    /// Physical clock offset exceeded allowed anti-drift threshold.
    ClockDriftExceeded { delta_ms: u64, max_delta_ms: u64 },
    /// Hash-chain VDF verification failed checkpoint or terminal digest check.
    InvalidVdfProof,
    /// Byzantine writer signed two conflicting digests for the same `(writer, seq)`.
    ByzantineEquivocationDetected { writer_id: [u8; 32], seq: u64 },
    /// Invalid Ed25519 key or signature in BFT broadcast message.
    InvalidSignature,
}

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

/// Hybrid Logical Clock with strict fail-closed anti-drift bounding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct HlcTimestamp {
    /// Physical wall time component in milliseconds.
    pub physical_ms: u64,
    /// Monotonic logical counter within a physical millisecond.
    pub logical: u32,
    /// Node tie-breaker ID.
    pub node_id: u32,
}

impl HlcTimestamp {
    /// Advances the local HLC on a local event against `wall_ms`.
    pub fn tick_local(self, wall_ms: u64, max_drift_ms: u64) -> Result<Self, CryptoFrontierError> {
        if self.physical_ms > wall_ms.saturating_add(max_drift_ms) {
            return Err(CryptoFrontierError::ClockDriftExceeded {
                delta_ms: self.physical_ms.saturating_sub(wall_ms),
                max_delta_ms: max_drift_ms,
            });
        }
        if wall_ms > self.physical_ms {
            Ok(Self {
                physical_ms: wall_ms,
                logical: 0,
                node_id: self.node_id,
            })
        } else {
            let next_logical =
                self.logical
                    .checked_add(1)
                    .ok_or(CryptoFrontierError::ClockDriftExceeded {
                        delta_ms: u64::MAX,
                        max_delta_ms: max_drift_ms,
                    })?;
            Ok(Self {
                physical_ms: self.physical_ms,
                logical: next_logical,
                node_id: self.node_id,
            })
        }
    }

    /// Merges a remote HLC timestamp after enforcing `max_drift_ms` anti-drift limits.
    pub fn recv_remote(
        self,
        wall_ms: u64,
        remote: Self,
        max_drift_ms: u64,
    ) -> Result<Self, CryptoFrontierError> {
        let local_ahead = self.physical_ms.saturating_sub(wall_ms);
        if local_ahead > max_drift_ms {
            return Err(CryptoFrontierError::ClockDriftExceeded {
                delta_ms: local_ahead,
                max_delta_ms: max_drift_ms,
            });
        }
        let ahead = remote.physical_ms.saturating_sub(wall_ms);
        if ahead > max_drift_ms {
            return Err(CryptoFrontierError::ClockDriftExceeded {
                delta_ms: ahead,
                max_delta_ms: max_drift_ms,
            });
        }
        let new_phys = wall_ms.max(self.physical_ms).max(remote.physical_ms);
        let new_logical = if new_phys == self.physical_ms && new_phys == remote.physical_ms {
            self.logical.max(remote.logical).checked_add(1).ok_or(
                CryptoFrontierError::ClockDriftExceeded {
                    delta_ms: u64::MAX,
                    max_delta_ms: max_drift_ms,
                },
            )?
        } else if new_phys == self.physical_ms {
            self.logical
                .checked_add(1)
                .ok_or(CryptoFrontierError::ClockDriftExceeded {
                    delta_ms: u64::MAX,
                    max_delta_ms: max_drift_ms,
                })?
        } else if new_phys == remote.physical_ms {
            remote
                .logical
                .checked_add(1)
                .ok_or(CryptoFrontierError::ClockDriftExceeded {
                    delta_ms: u64::MAX,
                    max_delta_ms: max_drift_ms,
                })?
        } else {
            0
        };
        Ok(Self {
            physical_ms: new_phys,
            logical: new_logical,
            node_id: self.node_id,
        })
    }
}

/// Non-malleable sequential `BLAKE3` verifiable delay proof with periodic checkpoints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HashChainVdfProof {
    /// Initial challenge seed.
    pub challenge: [u8; 32],
    /// Final sequential hash state after `steps` iterations.
    pub output: [u8; 32],
    /// Sequential iteration count.
    pub steps: u64,
    /// Interval between recorded checkpoint digests.
    pub checkpoint_stride: u64,
    /// `(step_index, digest)` checkpoints bound into `commitment`.
    pub checkpoints: Vec<(u64, [u8; 32])>,
    /// Canonical commitment across challenge, steps, output, and checkpoints.
    pub commitment: [u8; 32],
}

fn vdf_step(state: &[u8; 32], step_idx: u64) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(VDF_STEP_DOMAIN);
    h.update(state);
    h.update(&step_idx.to_le_bytes());
    *h.finalize().as_bytes()
}

fn vdf_proof_commitment(
    challenge: &[u8; 32],
    output: &[u8; 32],
    steps: u64,
    checkpoint_stride: u64,
    checkpoints: &[(u64, [u8; 32])],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(VDF_PROOF_DOMAIN);
    h.update(challenge);
    h.update(output);
    h.update(&steps.to_le_bytes());
    h.update(&checkpoint_stride.to_le_bytes());
    h.update(
        &u64::try_from(checkpoints.len())
            .unwrap_or(u64::MAX)
            .to_le_bytes(),
    );
    for (idx, dig) in checkpoints {
        h.update(&idx.to_le_bytes());
        h.update(dig);
    }
    *h.finalize().as_bytes()
}

impl HashChainVdfProof {
    /// Computes a deterministic sequential BLAKE3 VDF proof for `steps` iterations.
    pub fn prove(challenge: [u8; 32], steps: u64, checkpoint_stride: u64) -> Self {
        let bounded_steps = steps.clamp(1, MAX_VDF_STEPS);
        let stride = checkpoint_stride.max(1);
        let mut state = challenge;
        let mut checkpoints = Vec::new();
        for step_idx in 0..bounded_steps {
            state = vdf_step(&state, step_idx);
            let done = step_idx.saturating_add(1);
            if done % stride == 0 || done == bounded_steps {
                checkpoints.push((done, state));
            }
        }
        let commitment =
            vdf_proof_commitment(&challenge, &state, bounded_steps, stride, &checkpoints);
        Self {
            challenge,
            output: state,
            steps: bounded_steps,
            checkpoint_stride: stride,
            checkpoints,
            commitment,
        }
    }

    /// Deterministically verifies envelope integrity, exact checkpoint schedule, and terminal VDF output.
    pub fn verify(&self) -> Result<(), CryptoFrontierError> {
        if self.steps == 0 || self.steps > MAX_VDF_STEPS || self.checkpoint_stride == 0 {
            return Err(CryptoFrontierError::InvalidVdfProof);
        }
        let expected_commit = vdf_proof_commitment(
            &self.challenge,
            &self.output,
            self.steps,
            self.checkpoint_stride,
            &self.checkpoints,
        );
        if expected_commit != self.commitment {
            return Err(CryptoFrontierError::InvalidVdfProof);
        }
        let mut state = self.challenge;
        let mut next_cp_idx = 0_usize;
        for step_idx in 0..self.steps {
            state = vdf_step(&state, step_idx);
            let done = step_idx.saturating_add(1);
            if done % self.checkpoint_stride == 0 || done == self.steps {
                let Some(&(cp_step, cp_dig)) = self.checkpoints.get(next_cp_idx) else {
                    return Err(CryptoFrontierError::InvalidVdfProof);
                };
                if cp_step != done || cp_dig != state {
                    return Err(CryptoFrontierError::InvalidVdfProof);
                }
                next_cp_idx = next_cp_idx.saturating_add(1);
            }
        }
        if state != self.output || next_cp_idx != self.checkpoints.len() {
            return Err(CryptoFrontierError::InvalidVdfProof);
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct OramBlock {
    block_id: u64,
    leaf: usize,
    payload: [u8; 64],
}

/// Deterministic Path ORAM vault hiding access patterns for enclave nullifiers & passports.
#[derive(Clone, Debug)]
pub struct PathOramVault {
    depth: usize,
    num_leaves: usize,
    buckets: Vec<Vec<OramBlock>>,
    stash: Vec<OramBlock>,
    position_map: BTreeMap<u64, usize>,
    rng_state: u64,
}

fn bucket_index_for_leaf_level(leaf: usize, level: usize, depth: usize) -> usize {
    let shift = depth.saturating_sub(level);
    let prefix = leaf >> shift;
    ((1_usize << level).saturating_sub(1)).saturating_add(prefix)
}

impl PathOramVault {
    /// Creates an oblivious Path ORAM tree with `depth` levels (`2^depth` leaves, `Z=4` slots).
    pub fn new(depth: usize, seed: u64) -> Self {
        let clamped_depth = depth.clamp(1, 10);
        let num_buckets = (1_usize << (clamped_depth.saturating_add(1))).saturating_sub(1);
        let num_leaves = 1_usize << clamped_depth;
        Self {
            depth: clamped_depth,
            num_leaves,
            buckets: vec![Vec::new(); num_buckets],
            stash: Vec::new(),
            position_map: BTreeMap::new(),
            rng_state: seed ^ 0x517c_c1b7_2722_0a95,
        }
    }

    fn next_leaf(&mut self) -> usize {
        self.rng_state = self.rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let leaves = u64::try_from(self.num_leaves).unwrap_or(1).max(1);
        usize::try_from((z ^ (z >> 31)) % leaves).unwrap_or(0)
    }

    /// Reads or writes `block_id` along a full leaf-to-root oblivious path and evicts greedily.
    pub fn access(&mut self, block_id: u64, write_payload: Option<[u8; 64]>) -> Option<[u8; 64]> {
        let known = self.position_map.contains_key(&block_id);
        let old_leaf = self
            .position_map
            .get(&block_id)
            .copied()
            .unwrap_or_else(|| self.next_leaf());
        let new_leaf = self.next_leaf();
        if known || write_payload.is_some() {
            self.position_map.insert(block_id, new_leaf);
        }

        for level in 0..=self.depth {
            let bidx = bucket_index_for_leaf_level(old_leaf, level, self.depth);
            if let Some(bucket) = self.buckets.get_mut(bidx) {
                self.stash.append(bucket);
            }
        }

        let mut found_idx = None;
        for (i, blk) in self.stash.iter().enumerate() {
            if blk.block_id == block_id {
                found_idx = Some(i);
                break;
            }
        }

        let out_payload = if let Some(idx) = found_idx {
            let existing = self.stash.get_mut(idx)?;
            existing.leaf = new_leaf;
            if let Some(new_val) = write_payload {
                existing.payload = new_val;
            }
            Some(existing.payload)
        } else if let Some(new_val) = write_payload {
            self.stash.push(OramBlock {
                block_id,
                leaf: new_leaf,
                payload: new_val,
            });
            Some(new_val)
        } else {
            None
        };

        for level in (0..=self.depth).rev() {
            let bidx = bucket_index_for_leaf_level(old_leaf, level, self.depth);
            let target_prefix = old_leaf >> self.depth.saturating_sub(level);
            let mut next_stash = Vec::with_capacity(self.stash.len());
            for blk in self.stash.drain(..) {
                let blk_prefix = blk.leaf >> self.depth.saturating_sub(level);
                let fits_bucket = self.buckets.get(bidx).is_some_and(|b| b.len() < 4);
                if fits_bucket && blk_prefix == target_prefix {
                    if let Some(bucket) = self.buckets.get_mut(bidx) {
                        bucket.push(blk);
                    }
                } else {
                    next_stash.push(blk);
                }
            }
            self.stash = next_stash;
        }

        out_payload
    }

    /// Returns current stash length bounded under oblivious access eviction.
    pub fn stash_len(&self) -> usize {
        self.stash.len()
    }
}

/// Signed BFT state announcement validated before ITC/CRDT merges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignedWriterRoot {
    /// Writer Ed25519 verifying key.
    pub writer_pk: [u8; 32],
    /// Monotonic writer sequence counter.
    pub seq: u64,
    /// Root state digest signed by the writer for this sequence number.
    pub root_digest: [u8; 32],
    /// Strict Ed25519 signature over `(writer_pk, seq, root_digest)`.
    pub signature: [u8; 64],
}

fn bft_root_msg(writer_pk: &[u8; 32], seq: u64, root_digest: &[u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(BFT_ROOT_DOMAIN);
    h.update(writer_pk);
    h.update(&seq.to_le_bytes());
    h.update(root_digest);
    *h.finalize().as_bytes()
}

impl SignedWriterRoot {
    /// Signs a writer sequence root digest for BFT broadcast.
    pub fn sign(sk: &SigningKey, seq: u64, root_digest: [u8; 32]) -> Self {
        let writer_pk = sk.verifying_key().to_bytes();
        let msg = bft_root_msg(&writer_pk, seq, &root_digest);
        Self {
            writer_pk,
            seq,
            root_digest,
            signature: sk.sign(&msg).to_bytes(),
        }
    }
}

/// Rejects Byzantine equivocation when a writer signs conflicting digests at the same sequence.
#[derive(Clone, Debug, Default)]
pub struct BftEquivocationGuard {
    seen: BTreeMap<([u8; 32], u64), SignedWriterRoot>,
}

impl BftEquivocationGuard {
    /// Creates an empty equivocation guard.
    pub fn new() -> Self {
        Self::default()
    }

    /// Verifies signature and checks whether the writer equivocated at `(writer_pk, seq)`.
    pub fn admit(&mut self, msg: SignedWriterRoot) -> Result<(), CryptoFrontierError> {
        let digest = bft_root_msg(&msg.writer_pk, msg.seq, &msg.root_digest);
        let vk = VerifyingKey::from_bytes(&msg.writer_pk)
            .map_err(|_| CryptoFrontierError::InvalidSignature)?;
        let sig = Signature::from_bytes(&msg.signature);
        vk.verify_strict(&digest, &sig)
            .map_err(|_| CryptoFrontierError::InvalidSignature)?;

        let key = (msg.writer_pk, msg.seq);
        if let Some(prev) = self.seen.get(&key) {
            if prev.root_digest != msg.root_digest {
                return Err(CryptoFrontierError::ByzantineEquivocationDetected {
                    writer_id: msg.writer_pk,
                    seq: msg.seq,
                });
            }
            return Ok(());
        }
        self.seen.insert(key, msg);
        Ok(())
    }
}
