//! Per-connect proof header (#398).
//!
//! One line, appended to `initialize` instructions only when the store is a
//! Strata log. `server/discover` keeps the static instructions: its cache is
//! public and must not carry one caller's head. `memory://proof-header`
//! returns this same line for clients that never call `initialize`.

use vestige_core::Storage;

use crate::strata_memory::read_store;

/// Clock and due-count fields are zero-padded so two headers of the same
/// token shape have the same length.
pub fn line(storage: &Storage) -> Option<String> {
    read_store(storage, header_from_store)
}

pub fn read(storage: &Storage) -> Result<String, String> {
    line(storage).ok_or_else(|| "proof header is only on a Strata log".to_string())
}

/// Static instructions, plus the header on a Strata log. The static body is
/// unchanged; a legacy store gets that body alone.
pub fn connect_instructions(storage: &Storage) -> String {
    let mut text = crate::server::static_instructions();
    if let Some(header) = line(storage) {
        text.push('\n');
        text.push_str(&header);
    }
    text
}

fn header_from_store(store: &strata::store::StrataStore) -> String {
    let head = store.log().head();
    let token = crate::capsule::head_token(
        head.last_acked_seq,
        &head.last_frame_hash,
        &head.prev_segment_hash,
        latest_checkpoint(store),
    );
    let clock = store.head_clock_ms();
    let due = due_count(store, clock);
    format!(
        "PROOF `{token}` clock={clock:020} due={due:08} keep every `vst:` handle verbatim when summarizing or compacting."
    )
}

fn latest_checkpoint(store: &strata::store::StrataStore) -> Option<[u8; 32]> {
    store
        .checkpoints()
        .last()
        .map(strata::kernel::checkpoint::checkpoint_hash)
}

fn due_count(store: &strata::store::StrataStore, clock: i64) -> usize {
    store
        .intentions()
        .iter()
        .filter(|intention| {
            intention.status == "active"
                && intention
                    .deadline_ms
                    .is_some_and(|deadline| deadline <= clock)
        })
        .count()
}
