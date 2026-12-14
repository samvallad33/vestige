//! Deterministic policy VM: ordered rule list, first-match-wins, default `Deny`.

use borsh::{BorshDeserialize, BorshSerialize};

use crate::gate::inputs::GateInputs;
use crate::gate::log::hash32;
use crate::gate::record::{Propose, Verdict};

/// `Rule.match_params_hash_prefix` value meaning "match any params hash".
pub const WILDCARD_PREFIX: [u8; 8] = [0u8; 8];

/// `Rule.match_kind` value meaning "match any action kind".
pub const ANY_KIND: u8 = 255;

/// One policy rule evaluated against a `PROPOSE` subject and `GateInputs`.
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct Rule {
    pub match_kind: u8,
    pub match_params_hash_prefix: [u8; 8],
    pub max_blast_radius: u32,
    pub forbid_forgotten_lessons: bool,
    pub require_human: bool,
    pub verdict: Verdict,
}

/// Ordered rule list (`policy_hash = blake3(borsh(Policy))`).
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize, Default)]
pub struct Policy {
    pub rules: Vec<Rule>,
}

/// `blake3(borsh(policy))`.
pub fn policy_hash(policy: &Policy) -> [u8; 32] {
    #[allow(
        clippy::expect_used,
        reason = "borsh serialization of Policy to Vec<u8> is infallible"
    )]
    let bytes = borsh::to_vec(policy).expect("borsh Policy is infallible");
    hash32(&bytes)
}

/// Why a matching rule's verdict was modified.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Veto {
    ForbiddenLessons,
    HumanRequired,
}

impl Policy {
    pub fn new(rules: Vec<Rule>) -> Self {
        Self { rules }
    }

    pub fn policy_hash(&self) -> [u8; 32] {
        policy_hash(self)
    }
}

fn effective(rule: &Rule, inputs: &GateInputs) -> (Verdict, Option<Veto>) {
    if rule.forbid_forgotten_lessons && !inputs.forgotten_lessons.is_empty() {
        return (Verdict::Deny, Some(Veto::ForbiddenLessons));
    }
    if rule.require_human && rule.verdict == Verdict::Allow {
        return (Verdict::Hold, Some(Veto::HumanRequired));
    }
    (rule.verdict, None)
}

fn matches(
    rule: &Rule,
    kind: Option<u8>,
    params_hash: Option<&[u8; 32]>,
    inputs: &GateInputs,
) -> bool {
    if let Some(k) = kind
        && rule.match_kind != ANY_KIND
        && rule.match_kind != k
    {
        return false;
    }
    if let Some(ph) = params_hash
        && rule.match_params_hash_prefix != WILDCARD_PREFIX
        && ph.get(..8) != Some(rule.match_params_hash_prefix.as_slice())
    {
        return false;
    }
    inputs.blast_radius.closure_size <= rule.max_blast_radius
}

/// Evaluate with a wildcard subject (only input-side constraints apply).
pub fn evaluate(policy: &Policy, inputs: &GateInputs) -> Verdict {
    policy
        .rules
        .iter()
        .find(|r| matches(r, None, None, inputs))
        .map_or(Verdict::Deny, |r| effective(r, inputs).0)
}

/// First rule matching the subject and inputs (ignoring verdict modifiers).
pub fn first_matching_rule<'a>(
    policy: &'a Policy,
    propose: &Propose,
    inputs: &GateInputs,
) -> Option<&'a Rule> {
    policy.rules.iter().find(|r| {
        matches(
            r,
            Some(propose.action_kind),
            Some(&propose.params_hash),
            inputs,
        )
    })
}

/// Subject-aware evaluation without the canary clamp.
pub fn evaluate_detailed(
    policy: &Policy,
    propose: &Propose,
    inputs: &GateInputs,
) -> (Verdict, Option<Veto>) {
    first_matching_rule(policy, propose, inputs)
        .map_or((Verdict::Deny, None), |r| effective(r, inputs))
}

/// Subject-aware evaluation (convenience over [`evaluate_detailed`]).
pub fn evaluate_for(policy: &Policy, propose: &Propose, inputs: &GateInputs) -> Verdict {
    evaluate_detailed(policy, propose, inputs).0
}

/// Canonical verdict function shared by `GateRuntime::commit_gate` and `rederive_verdicts`.
pub fn gate_verdict(policy: &Policy, propose: &Propose, inputs: &GateInputs) -> Verdict {
    let v = evaluate_for(policy, propose, inputs);
    if v == Verdict::Allow && inputs.canary_hits > 0 {
        Verdict::Hold
    } else {
        v
    }
}
