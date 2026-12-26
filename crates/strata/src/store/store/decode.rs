use super::{
    AnchorRecord, BorshDeserialize, BorshSerialize, Checkpoint, ConnectionRecord, IntentionRecord,
    NodeRecord, StoreError, StoreOp,
};

pub(super) fn echo_original(content: &str) -> Option<&str> {
    let id = content.lines().next()?.strip_prefix("duplicate of ")?;
    (!id.is_empty() && !id.contains(char::is_whitespace)).then_some(id)
}

pub(super) fn borsh_vec<T: BorshSerialize>(value: &T) -> Result<Vec<u8>, StoreError> {
    borsh::to_vec(value).map_err(|e| StoreError::Encode(e.to_string()))
}

pub(super) fn admission_now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

#[derive(BorshSerialize)]
pub(super) struct StateDigest<'a> {
    pub(super) nodes: Vec<(&'a str, &'a NodeRecord)>,
    pub(super) origins: Vec<(&'a str, u64)>,
    pub(super) edges: &'a [ConnectionRecord],
    pub(super) fsrs_root: [u8; 32],
    pub(super) checkpoints: Vec<[u8; 32]>,
    pub(super) orphan_writes: u64,
    pub(super) reviewed_at: Vec<(u64, i64)>,
    pub(super) intentions: Vec<(&'a str, &'a IntentionRecord)>,
    pub(super) anchors: Vec<&'a AnchorRecord>,
}

pub(crate) fn decode_exact<T: BorshDeserialize + BorshSerialize>(payload: &[u8]) -> Option<T> {
    let value = T::try_from_slice(payload).ok()?;
    (borsh::to_vec(&value).ok()? == payload).then_some(value)
}

#[derive(Debug)]
pub(crate) enum WritePayload {
    StoreOp(StoreOp),
    ImportedNode(strata::migrate::NodeRecord),
    Neither,
}

#[derive(Debug)]
pub(crate) enum CheckpointPayload {
    Checkpoint(Checkpoint),
    ImportedEdge(strata::migrate::EdgeRecord),
    Neither,
}

pub(crate) fn migration_node(payload: &[u8]) -> Option<strata::migrate::NodeRecord> {
    decode_exact::<strata::migrate::NodeRecord>(payload)
        .filter(|node| node.record_version == strata::migrate::RECORD_VERSION)
}

pub(crate) fn migration_edge(payload: &[u8]) -> Option<strata::migrate::EdgeRecord> {
    decode_exact::<strata::migrate::EdgeRecord>(payload)
        .filter(|edge| edge.record_version == strata::migrate::RECORD_VERSION)
}
