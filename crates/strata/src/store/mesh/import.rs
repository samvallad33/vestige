//! Peer chain import, identity fork, denial/equivocation receipts, and local chain loading.

use std::fs;
use std::path::{Path, PathBuf};

use borsh::BorshDeserialize;
use ed25519_dalek::VerifyingKey;
use strata::gate::record::action_kind;
use strata::gate::rederive_verdicts;
use strata::{
    FrameRecord, ReplicaLog, SignedHead, consistency_proof, merkle_root, verify_consistency,
    verify_head,
};

use crate::store::op::{ClaimRef, FrameFail, StoreOp, is_mesh_receipt};
use crate::store::store::{hash32, mesh_grant_params};
use crate::store::{AdmissionContext, StoreError, StrataStore};

use super::fold::fold_chains;
use super::peer::{
    ReadLog, admitted_effects, check_peer_range, effect_names, gate_events_of, hash_nodes,
    read_manifest, read_replica_entry, verdict_byte, write_private,
};
use super::types::{
    ACTIVE_WRITER, ChainIn, ChainManifest, EffectIn, HeadWire, ImportReport, KEY_FILE,
    MeshProjection, canonical_handle, fingerprint, mesh_grant_context, writer_did,
};

impl StrataStore {
    /// Verify peer chain `src` and fold any newly admitted range.
    pub fn import_chain(
        &mut self,
        src: &Path,
        ctx: &AdmissionContext,
    ) -> Result<ImportReport, StoreError> {
        let _tx = self.begin_write_tx()?;
        if src.join(KEY_FILE).exists() {
            return Err(StoreError::InvalidInput(
                "import refused: source contains strata.key, which a replica never reads".into(),
            ));
        }
        let manifest = read_manifest(src)?;
        if writer_did(&manifest.verifying_key) != manifest.writer_did {
            return Err(StoreError::InvalidInput(
                "manifest writer did does not match the verifying key".into(),
            ));
        }
        let key = VerifyingKey::from_bytes(&manifest.verifying_key).map_err(|_| {
            StoreError::InvalidInput("manifest verifying key is not ed25519".into())
        })?;
        if manifest.writer_did == self.writer_did() {
            return Err(StoreError::InvalidInput(
                "this store's writer key already matches the source; run vestige mesh fork-identity"
                    .into(),
            ));
        }
        let local_policy = self.policy.policy_hash();
        if manifest.policy_hash != local_policy {
            let seq = self.admit_mesh_write(StoreOp::PolicyMismatch {
                local_hash: local_policy,
                peer_hash: manifest.policy_hash,
            })?;
            return Ok(self.report(Some(seq), false, false, true, false));
        }
        if !self.mesh.grants.contains_key(&manifest.writer_did) {
            self.grant_writer(
                manifest.verifying_key,
                manifest.scopes.clone(),
                manifest.endpoint_binding.clone(),
                ctx,
            )?;
        }
        if self.mesh.quarantined.contains(&manifest.writer_did) {
            return Err(StoreError::InvalidInput(format!(
                "writer {} is quarantined",
                manifest.writer_did
            )));
        }
        let replica_dir = self.chain_dir(&fingerprint(&manifest.verifying_key));
        let mut replica = ReplicaLog::open(&replica_dir, key)?;
        if let Err(err) = replica.sync_from_dir(src) {
            if err.to_string().contains("equivocation") {
                let seq = self.record_equivocation(&manifest)?;
                return Ok(self.report(Some(seq), false, false, false, true));
            }
            return Err(err.into());
        }
        let frames = replica.read_frames()?;
        Self::verify_signed_head(&manifest, &frames)?;
        let (events, gate_seqs) = gate_events_of(&frames);
        let failures = check_peer_range(&events, &self.policy, &manifest.writer_did, &gate_seqs);
        if !failures.is_empty() {
            let seq = self.admit_mesh_write(StoreOp::DenyRange {
                writer_did: manifest.writer_did.clone(),
                failures,
            })?;
            return Ok(self.report(Some(seq), false, true, false, false));
        }
        let previous = self
            .mesh
            .merges
            .iter()
            .filter(|merge| merge.writer_did == manifest.writer_did)
            .map(|merge| merge.to_seq)
            .max()
            .unwrap_or(0);
        let head = frames.last().map_or(0, |frame| frame.seq);
        if head <= previous {
            return Ok(self.report(None, true, false, false, false));
        }
        let effects = admitted_effects(&manifest.writer_did, &frames);
        if effects
            .iter()
            .filter(|effect| effect.data_seq > previous)
            .all(|effect| is_mesh_receipt(&effect.op))
        {
            return Ok(self.report(None, true, false, false, false));
        }
        let hashes: Vec<[u8; 32]> = frames.iter().map(|frame| frame.payload_blake3).collect();
        let prev_count = usize::try_from(previous)
            .unwrap_or(usize::MAX)
            .min(hashes.len());
        let proof = consistency_proof(&hashes, prev_count);
        let old_root = merkle_root(hashes.get(..prev_count).unwrap_or(&hashes));
        let new_root = merkle_root(&hashes);
        if prev_count > 0
            && !verify_consistency(prev_count, hashes.len(), &old_root, &new_root, &proof)
        {
            let seq = self.record_equivocation(&manifest)?;
            return Ok(self.report(Some(seq), false, false, false, true));
        }
        let proof_hash = hash_nodes(&proof);
        let rederive_hash = hash32(
            &rederive_verdicts(&ReadLog { events: &events }, &self.policy)
                .map_err(|err| StoreError::Gate(err.to_string()))?
                .iter()
                .flat_map(|(seq, verdict)| {
                    let mut bytes = seq.to_le_bytes().to_vec();
                    bytes.push(verdict_byte(*verdict));
                    bytes
                })
                .collect::<Vec<_>>(),
        );
        let projected = self.project_with(Some(&(manifest.writer_did.clone(), head)));
        let conflicts: Vec<ClaimRef> = projected
            .conflicts
            .iter()
            .flat_map(|conflict| [conflict.left.clone(), conflict.right.clone()])
            .collect();
        let seq = self.admit_mesh_write(StoreOp::MergeChain {
            writer_did: manifest.writer_did.clone(),
            from_seq: previous.saturating_add(1),
            to_seq: head,
            signed_head: manifest.signed_head.clone(),
            consistency_proof_hash: proof_hash,
            rederive_hash,
            mesh_digest_after: projected.digest,
            conflicts,
        })?;
        self.record_new_conflicts(&projected)?;
        self.fold_peer_purges(&manifest.writer_did, &effects, previous)?;
        Ok(self.report(Some(seq), false, false, false, false))
    }

    /// Fork a new writer identity chain recording the current chain tail as fork genesis,
    /// atomically activating `mesh/fork-log` and swapping this live store handle onto it.
    pub fn fork_identity(&mut self) -> Result<String, StoreError> {
        let old_lock = self.begin_write_tx()?;
        let old_did = self.writer_did();
        let was_strict = self.strict_provenance;
        let frames = self.log.read_frames(1)?;
        let (seq, frame) = frames
            .last()
            .map_or((0, [0u8; 32]), |frame| (frame.seq, frame.frame_hash));
        let new_log = self.dir.join("mesh/fork-log");
        if new_log.exists() {
            return Err(StoreError::InvalidInput(
                "mesh/fork-log already exists".into(),
            ));
        }
        let export_dir = self.dir.join("mesh/fork-export");
        let _ = fs::remove_dir_all(&export_dir);
        self.export_chain(&export_dir)?;

        let meta_live = self.dir.join(crate::store::store::META_NAME);
        let meta_pending = self
            .dir
            .join(format!("{}.pending", crate::store::store::META_NAME));
        let meta_backup = self.dir.join("mesh/pre-fork-store.meta");
        if let Some(parent) = meta_backup.parent() {
            fs::create_dir_all(parent)?;
        }
        let had_meta = meta_live.exists();
        if had_meta {
            crate::log::rename_with_windows_retry(&meta_live, &meta_backup)?;
        }
        let _ = fs::remove_file(&meta_pending);

        let forked = (|| -> Result<StrataStore, StoreError> {
            let mut fresh =
                StrataStore::open_log_with_policy(&self.dir, &new_log, self.policy.clone())?;
            fresh.admit_mesh_write(StoreOp::ForkGenesis {
                derived_from_did: old_did,
                derived_from_seq: seq,
                derived_from_frame: frame,
            })?;
            fresh.import_chain(&export_dir, &mesh_grant_context())?;
            let active_path = self.dir.join(ACTIVE_WRITER);
            if let Some(parent) = active_path.parent() {
                fs::create_dir_all(parent)?;
            }
            let tmp_active = self
                .dir
                .join(format!("mesh/active-writer.{}.tmp", std::process::id()));
            write_private(&tmp_active, b"mesh/fork-log\n")?;
            crate::log::rename_with_windows_retry(&tmp_active, &active_path)?;
            if let Some(parent) = active_path.parent() {
                crate::store::store::sync_dir(parent)?;
            }
            crate::store::store::sync_dir(&self.dir)?;
            fresh.strict_provenance = was_strict;
            Ok(fresh)
        })();

        let _ = fs::remove_dir_all(&export_dir);
        match forked {
            Ok(fresh) => {
                let _ = fs::remove_file(&meta_backup);
                let new_did = fresh.writer_did();
                drop(old_lock);
                *self = fresh;
                Ok(new_did)
            }
            Err(err) => {
                let _ = fs::remove_dir_all(&new_log);
                if had_meta
                    && meta_backup.exists()
                    && let Err(rb_err) =
                        crate::log::rename_with_windows_retry(&meta_backup, &meta_live)
                {
                    return Err(crate::error::StrataError::Corrupt(format!(
                        "{err}; rollback meta rename failed: {rb_err}"
                    ))
                    .into());
                }
                Err(err)
            }
        }
    }

    /// Record that a peer range failed re-derivation without folding it.
    pub fn deny_range(
        &mut self,
        writer_did: &str,
        failures: Vec<FrameFail>,
    ) -> Result<u64, StoreError> {
        self.admit_mesh_write(StoreOp::DenyRange {
            writer_did: writer_did.to_string(),
            failures,
        })
    }

    /// Record a scheduling index mismatch receipt.
    pub fn record_index_mismatch(
        &mut self,
        sender_did: &str,
        segment: u64,
        handle: &str,
    ) -> Result<u64, StoreError> {
        self.admit_mesh_write(StoreOp::IndexMismatch {
            sender_did: sender_did.to_string(),
            segment,
            handle: handle.to_string(),
        })
    }

    pub(super) fn effect_index_has_receipt(&self, id: &str) -> bool {
        id.strip_prefix("eff-")
            .and_then(|rest| u64::from_str_radix(rest, 16).ok())
            .and_then(|seq| self.effect_by_seq(seq).ok().flatten())
            .is_some()
    }

    pub(super) fn foreign_ids(&self, id: &str) -> Vec<String> {
        let mut found = Vec::new();
        let Ok(dirs) = fs::read_dir(self.dir.join("mesh/chains")) else {
            return found;
        };
        for entry in dirs.flatten() {
            let Some((did, frames)) = read_replica_entry(&entry.path()) else {
                continue;
            };
            if self.mesh.grants.contains_key(&did)
                && admitted_effects(&did, &frames)
                    .iter()
                    .any(|effect| effect_names(&effect.op, id))
            {
                found.push(canonical_handle(&did, id));
            }
        }
        found.sort();
        found.dedup();
        found
    }

    fn report(
        &self,
        receipt_seq: Option<u64>,
        receipt_only: bool,
        denied: bool,
        policy_mismatch: bool,
        equivocation: bool,
    ) -> ImportReport {
        ImportReport {
            receipt_seq,
            mesh_digest: self.mesh_digest(),
            receipt_only,
            denied,
            policy_mismatch,
            equivocation,
        }
    }

    fn record_equivocation(&mut self, manifest: &ChainManifest) -> Result<u64, StoreError> {
        let previous = self
            .mesh
            .merges
            .iter()
            .rev()
            .find(|merge| merge.writer_did == manifest.writer_did)
            .map_or_else(Vec::new, |merge| merge.signed_head.clone());
        self.admit_mesh_write(StoreOp::Equivocation {
            writer_did: manifest.writer_did.clone(),
            head_a: previous,
            head_b: manifest.signed_head.clone(),
        })
    }

    fn verify_signed_head(
        manifest: &ChainManifest,
        frames: &[FrameRecord],
    ) -> Result<(), StoreError> {
        let wire = HeadWire::try_from_slice(&manifest.signed_head).map_err(|err| {
            StoreError::InvalidInput(format!("signed head does not decode: {err}"))
        })?;
        let head = SignedHead {
            seq: wire.seq,
            frame_hash: wire.frame_hash,
            merkle_root: wire.merkle_root,
            signature: wire.signature,
        };
        let key = VerifyingKey::from_bytes(&manifest.verifying_key)
            .map_err(|_| StoreError::InvalidInput("verifying key is not ed25519".into()))?;
        if !verify_head(&key, &head) {
            return Err(StoreError::InvalidInput(
                "signed head does not verify under the pinned key".into(),
            ));
        }
        let hashes: Vec<[u8; 32]> = frames.iter().map(|frame| frame.payload_blake3).collect();
        if merkle_root(&hashes) != head.merkle_root {
            return Err(StoreError::InvalidInput(
                "signed head merkle root does not match the frames".into(),
            ));
        }
        let (seq, frame_hash) = frames
            .last()
            .map_or((0, [0u8; 32]), |f| (f.seq, f.frame_hash));
        if head.seq != seq || head.frame_hash != frame_hash {
            return Err(StoreError::InvalidInput(
                "signed head does not name the chain tail".into(),
            ));
        }
        Ok(())
    }

    fn record_new_conflicts(&mut self, projected: &MeshProjection) -> Result<(), StoreError> {
        for conflict in &projected.conflicts {
            let already = self.mesh.conflicts.iter().any(|note| {
                note.left.frame_hash == conflict.left.frame_hash
                    && note.right.frame_hash == conflict.right.frame_hash
            });
            if !already {
                self.admit_mesh_write(StoreOp::ConflictRecord {
                    subject_id: conflict.subject_id.clone(),
                    field_id: conflict.field_id.clone(),
                    left: conflict.left.clone(),
                    right: conflict.right.clone(),
                })?;
            }
        }
        Ok(())
    }

    fn fold_peer_purges(
        &mut self,
        writer: &str,
        effects: &[EffectIn],
        previous: u64,
    ) -> Result<(), StoreError> {
        for effect in effects.iter().filter(|e| e.data_seq > previous) {
            if let StoreOp::PurgeTombstone { memory_id } = &effect.op {
                self.admit_mesh_write(StoreOp::TombstoneReceipt {
                    memory_id: memory_id.clone(),
                    writer_did: writer.to_string(),
                    peer_seq: effect.data_seq,
                })?;
            }
        }
        Ok(())
    }

    pub(super) fn admit_mesh_write(&mut self, op: StoreOp) -> Result<u64, StoreError> {
        self.admit_mesh(op, action_kind::WRITE, &AdmissionContext::default())
    }

    pub(super) fn admit_mesh(
        &mut self,
        op: StoreOp,
        kind: u8,
        ctx: &AdmissionContext,
    ) -> Result<u64, StoreError> {
        let params = (kind == action_kind::GRANT)
            .then(|| mesh_grant_params(ctx))
            .flatten();
        let (effect_seq, _) = self.admit_write_with_params(op, kind, Vec::new(), params)?;
        if let Some(note) = self.mesh.merges.last_mut()
            && note.effect_seq == 0
        {
            note.effect_seq = effect_seq;
        }
        if let Some(note) = self.mesh.conflicts.last_mut()
            && note.effect_seq == 0
        {
            note.effect_seq = effect_seq;
        }
        Ok(effect_seq)
    }

    pub(super) fn chain_dir(&self, fp: &str) -> PathBuf {
        self.dir.join("mesh/chains").join(fp)
    }

    pub(super) fn project(&self) -> MeshProjection {
        self.project_with(None)
    }

    fn project_with(&self, extra: Option<&(String, u64)>) -> MeshProjection {
        fold_chains(&self.chains(extra))
    }

    pub(super) fn chains(&self, extra: Option<&(String, u64)>) -> Vec<ChainIn> {
        let local_frames = self.log.read_frames(1).unwrap_or_default(); // SILENT-OK: pure no-tracing crate; matches existing chains() contract
        let mut chains = vec![ChainIn {
            writer: self.writer_did(),
            frames: local_frames,
            admitted_to: u64::MAX,
        }];
        if let Ok(entries) = fs::read_dir(self.dir.join("mesh/chains")) {
            for entry in entries.flatten() {
                let Some((did, frames)) = read_replica_entry(&entry.path()) else {
                    continue;
                };
                if !self.mesh.grants.contains_key(&did) || self.mesh.quarantined.contains(&did) {
                    continue;
                }
                let mut admitted = self
                    .mesh
                    .merges
                    .iter()
                    .filter(|merge| merge.writer_did == did)
                    .map(|merge| merge.to_seq)
                    .max()
                    .unwrap_or(0);
                if let Some((writer, to)) = extra
                    && writer == &did
                {
                    admitted = admitted.max(*to);
                }
                chains.push(ChainIn {
                    writer: did,
                    frames,
                    admitted_to: admitted,
                });
            }
        }
        chains
    }
}
