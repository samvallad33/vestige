//! Public `StrataStore` mesh inspection, grant, data-key, replication, and export methods.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use ed25519_dalek::VerifyingKey;
use strata::ReplicaLog;
use strata::gate::record::action_kind;

use crate::store::op::{FrameFail, StoreOp};
use crate::store::{AdmissionContext, StoreError, StrataStore};

use super::peer::{data_key_path, owned_included, seg_files, write_private};
use super::types::{
    ChainManifest, DATA_KEY_DOMAIN, HeadWire, KEY_FILE, MANIFEST, MeshProjection, OpenConflict,
    PinnedWriter, canonical_handle, fingerprint, writer_did,
};

impl StrataStore {
    /// Sign `message` with this store's log key.
    pub fn sign_bytes(&self, message: &[u8]) -> [u8; 64] {
        self.log.sign_bytes(message)
    }

    /// 32-byte Ed25519 verifying key of this store's log.
    pub fn verifying_key_bytes(&self) -> [u8; 32] {
        self.log.verifying_key().to_bytes()
    }

    /// Last acked `(seq, frame_hash)` of a replica, if present.
    pub fn replica_head(
        &self,
        verifying_key: [u8; 32],
    ) -> Result<Option<(u64, [u8; 32])>, StoreError> {
        let dir = self.chain_dir(&fingerprint(&verifying_key));
        if !dir.exists() {
            return Ok(None);
        }
        let key = VerifyingKey::from_bytes(&verifying_key)
            .map_err(|_| StoreError::InvalidInput("verifying key is not ed25519".into()))?;
        let frames = strata::read_replica_frames(&dir, &key)?;
        Ok(frames.last().map(|frame| (frame.seq, frame.frame_hash)))
    }

    /// `did:key` of this store's log verifying key.
    pub fn writer_did(&self) -> String {
        writer_did(&self.log.verifying_key().to_bytes())
    }

    /// Writer-qualified mesh handle for `id`.
    pub fn canonical_handle(&self, id: &str) -> String {
        canonical_handle(&self.writer_did(), id)
    }

    /// Data directory the store was opened from.
    pub fn data_dir(&self) -> &Path {
        &self.dir
    }

    /// BLAKE3 digest of the merged mesh fold.
    pub fn mesh_digest(&self) -> [u8; 32] {
        self.project().digest
    }

    /// Admitted live `UpsertNode` contents across this writer and granted replicas.
    pub fn mesh_upsert_contents(&self) -> Vec<String> {
        let mut out = Vec::new();
        for chain in self.chains(None) {
            for effect in owned_included(&chain) {
                if let StoreOp::UpsertNode { record } = effect.op
                    && record.is_live()
                {
                    out.push(record.content);
                }
            }
        }
        out
    }

    /// Writer -> last included frame seq frontier.
    pub fn mesh_frontier(&self) -> BTreeMap<String, u64> {
        self.project().frontier
    }

    /// Full merged projection across chains.
    pub fn mesh_projection(&self) -> MeshProjection {
        self.project()
    }

    /// Conflict receipts appended by this device.
    pub fn mesh_conflict_receipts(&self) -> Vec<OpenConflict> {
        self.mesh
            .conflicts
            .iter()
            .map(|note| OpenConflict {
                subject_id: note.subject_id.clone(),
                field_id: note.field_id.clone(),
                left: note.left.clone(),
                right: note.right.clone(),
            })
            .collect()
    }

    /// Granted writer DIDs.
    pub fn mesh_grants(&self) -> Vec<String> {
        self.mesh.grants.keys().cloned().collect()
    }

    /// Pinned public key and policy for `writer_did`.
    pub fn pinned_writer(&self, writer_did: &str) -> Option<PinnedWriter> {
        self.mesh.grants.get(writer_did).map(|grant| PinnedWriter {
            verifying_key: grant.verifying_key,
            policy_hash: grant.policy_hash,
            scopes: grant.scopes.clone(),
            endpoint_binding: grant.endpoint_binding.clone(),
        })
    }

    /// Admitted merge ranges `(writer_did, from_seq, to_seq, effect_seq)`.
    pub fn mesh_merges(&self) -> Vec<(String, u64, u64, u64)> {
        self.mesh
            .merges
            .iter()
            .map(|m| (m.writer_did.clone(), m.from_seq, m.to_seq, m.effect_seq))
            .collect()
    }

    /// Memory ids whose local data keys were destroyed.
    pub fn mesh_tombstones(&self) -> Vec<String> {
        self.mesh.tombstones.clone()
    }

    /// True when `writer` is quarantined for equivocation.
    pub fn mesh_quarantined(&self, writer: &str) -> bool {
        self.mesh.quarantined.contains(writer)
    }

    /// Policy-mismatch receipts `(local_hash, peer_hash)`.
    pub fn mesh_policy_mismatches(&self) -> Vec<([u8; 32], [u8; 32])> {
        self.mesh.policy_mismatches.clone()
    }

    /// Range denials recorded by this device.
    pub fn mesh_denials(&self) -> Vec<(String, Vec<FrameFail>)> {
        self.mesh.denies.clone()
    }

    /// Index-mismatch receipts `(sender_did, segment, handle)`.
    pub fn mesh_index_mismatches(&self) -> Vec<(String, u64, String)> {
        self.mesh.index_mismatches.clone()
    }

    /// Fork genesis records `(derived_from_did, derived_from_seq, derived_from_frame)`.
    pub fn mesh_forks(&self) -> Vec<(String, u64, [u8; 32])> {
        self.mesh
            .forks
            .iter()
            .map(|f| {
                (
                    f.derived_from_did.clone(),
                    f.derived_from_seq,
                    f.derived_from_frame,
                )
            })
            .collect()
    }

    /// Resolve a bare id across local records and unambiguous foreign chains.
    pub fn resolve_bare_id(&self, id: &str) -> Result<String, StoreError> {
        if self.nodes.contains_key(id) || self.effect_index_has_receipt(id) {
            return Ok(id.to_string());
        }
        let found = self.foreign_ids(id);
        match found.as_slice() {
            [] => Err(StoreError::NotFound(format!("no record {id}"))),
            [single] => Ok(single.clone()),
            _ => Err(StoreError::InvalidInput(format!(
                "bare id {id} is ambiguous: {}",
                found.join(", ")
            ))),
        }
    }

    /// Admit a remote writer grant (held unless `ctx` is human-confirmed `mesh-grant`).
    pub fn grant_writer(
        &mut self,
        verifying_key: [u8; 32],
        scopes: Vec<String>,
        endpoint_binding: Vec<u8>,
        ctx: &AdmissionContext,
    ) -> Result<u64, StoreError> {
        let op = StoreOp::GrantWriter {
            writer_did: writer_did(&verifying_key),
            verifying_key,
            policy_hash: self.policy.policy_hash(),
            scopes,
            endpoint_binding,
        };
        self.admit_mesh(op, action_kind::GRANT, ctx)
    }

    /// Assert one claim slot.
    pub fn assert_claim(
        &mut self,
        subject_id: &str,
        field_id: &str,
        value: &[u8],
        valid_from_ms: i64,
        valid_until_ms: i64,
    ) -> Result<u64, StoreError> {
        self.admit_mesh_write(StoreOp::AssertClaim {
            subject_id: subject_id.to_string(),
            field_id: field_id.to_string(),
            value: value.to_vec(),
            valid_from_ms,
            valid_until_ms,
        })
    }

    /// Bind a local data-key file for `memory_id`.
    pub fn bind_data_key(&self, memory_id: &str) -> Result<(), StoreError> {
        let path = data_key_path(&self.dir, memory_id)?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut material = Vec::with_capacity(DATA_KEY_DOMAIN.len() + 32 + memory_id.len());
        material.extend_from_slice(DATA_KEY_DOMAIN);
        material.extend_from_slice(&self.log.verifying_key().to_bytes());
        material.extend_from_slice(memory_id.as_bytes());
        write_private(&path, blake3::hash(&material).as_bytes())
    }

    /// True when the data-key file for `memory_id` is still on disk.
    pub fn data_key_present(&self, memory_id: &str) -> bool {
        data_key_path(&self.dir, memory_id).is_ok_and(|path| path.is_file())
    }

    /// Destroy the local data key and append a purge plus tombstone receipt.
    pub fn purge_local(&mut self, memory_id: &str) -> Result<u64, StoreError> {
        let purge = self.admit_mesh_write(StoreOp::PurgeTombstone {
            memory_id: memory_id.to_string(),
        })?;
        self.admit_mesh_write(StoreOp::TombstoneReceipt {
            memory_id: memory_id.to_string(),
            writer_did: self.writer_did(),
            peer_seq: 0,
        })?;
        Ok(purge)
    }

    fn open_peer_replica(
        &self,
        verifying_key: [u8; 32],
        src: &Path,
    ) -> Result<ReplicaLog, StoreError> {
        if src.join(KEY_FILE).exists() {
            return Err(StoreError::InvalidInput(
                "replica refused a source that contains strata.key".into(),
            ));
        }
        let key = VerifyingKey::from_bytes(&verifying_key)
            .map_err(|_| StoreError::InvalidInput("verifying key is not ed25519".into()))?;
        Ok(ReplicaLog::open(
            self.chain_dir(&fingerprint(&verifying_key)),
            key,
        )?)
    }

    /// Copy peer segment bytes into the replica without admitting them.
    pub fn replicate_from(&self, verifying_key: [u8; 32], src: &Path) -> Result<u64, StoreError> {
        let mut replica = self.open_peer_replica(verifying_key, src)?;
        replica.sync_from_dir(src)?;
        Ok(replica.last_acked_seq()?)
    }

    /// Copy at most one new peer frame into the replica, returning its ack or `None` if caught up.
    pub fn replicate_frame(
        &self,
        verifying_key: [u8; 32],
        src: &Path,
    ) -> Result<Option<(u64, [u8; 32])>, StoreError> {
        let mut replica = self.open_peer_replica(verifying_key, src)?;
        for _ in 0..8 {
            let step = replica.sync_frames(src, 1)?;
            if step.last_ack.is_some() {
                return Ok(step.last_ack);
            }
            if step.caught_up {
                return Ok(None);
            }
        }
        Err(StoreError::InvalidInput(
            "replica made no progress copying the peer chain".into(),
        ))
    }

    /// Export this writer's segments and a public manifest to `dest` without `strata.key`.
    pub fn export_chain(&self, dest: &Path) -> Result<(), StoreError> {
        if dest.join(KEY_FILE).exists() {
            return Err(StoreError::InvalidInput(
                "export destination already contains strata.key".into(),
            ));
        }
        fs::create_dir_all(dest)?;
        for path in seg_files(self.log.directory())? {
            let name = path
                .file_name()
                .ok_or_else(|| StoreError::InvalidInput("segment has no name".into()))?;
            fs::copy(&path, dest.join(name))?;
        }
        for sidecar in ["head.state", "head.sig"] {
            let side_src = self.log.directory().join(sidecar);
            if side_src.is_file() {
                fs::copy(&side_src, dest.join(sidecar))?;
            }
        }
        let head = self.log.sign_mesh_head()?;
        let key = self.log.verifying_key().to_bytes();
        let manifest = ChainManifest {
            version: 1,
            writer_did: writer_did(&key),
            verifying_key: key,
            policy_hash: self.policy.policy_hash(),
            signed_head: borsh::to_vec(&HeadWire {
                seq: head.seq,
                frame_hash: head.frame_hash,
                merkle_root: head.merkle_root,
                signature: head.signature,
            })
            .map_err(|err| StoreError::Encode(err.to_string()))?,
            scopes: Vec::new(),
            endpoint_binding: Vec::new(),
        };
        fs::write(
            dest.join(MANIFEST),
            borsh::to_vec(&manifest).map_err(|err| StoreError::Encode(err.to_string()))?,
        )?;
        fs::write(dest.join("writer.pub"), key)?;
        if dest.join(KEY_FILE).exists() {
            return Err(StoreError::InvalidInput(
                "export wrote strata.key; that file must not leave the writer".into(),
            ));
        }
        Ok(())
    }
}
