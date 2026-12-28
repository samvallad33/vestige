//! Anti-drift Hybrid Logical Clocks (`HlcTimestamp`) and checkpointed `BLAKE3` VDF proofs.

use super::CryptoFrontierError;

const VDF_STEP_DOMAIN: &[u8] = b"vestige:vdf:step:v1";
const VDF_PROOF_DOMAIN: &[u8] = b"vestige:vdf:proof:v1";
const MAX_VDF_STEPS: u64 = 1_000_000;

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
