//! Per-connect Strata proof header (#398).

use vestige_core::Storage;

use crate::strata_memory::read_store;

pub fn line(storage: &Storage) -> Option<String> {
    read_store(storage, header_from_store)
}

pub fn read(storage: &Storage) -> Result<String, String> {
    line(storage).ok_or_else(|| "proof header is only on a Strata log".to_string())
}

pub fn connect_instructions(storage: &Storage) -> String {
    connect_instructions_for_surface(storage, crate::server::ToolSurface::Agent3Tool)
}

pub fn connect_instructions_for_surface(
    storage: &Storage,
    surface: crate::server::ToolSurface,
) -> String {
    let mut text = crate::server::static_instructions_for_surface(surface);
    if let Some(header) = line(storage) {
        text.push('\n');
        text.push_str(&header);
    }
    text
}

fn header_from_store(store: &strata::store::StrataStore) -> String {
    let head = store.log().head();
    let checkpoint = store
        .checkpoints()
        .last()
        .map(strata::kernel::checkpoint::checkpoint_hash);
    let token = crate::capsule::head_token(
        head.last_acked_seq,
        &head.last_frame_hash,
        &head.prev_segment_hash,
        checkpoint,
    );
    let clock = store.head_clock_ms();
    let due = store
        .intentions()
        .iter()
        .filter(|i| i.status == "active" && i.deadline_ms.is_some_and(|d| d <= clock))
        .count();
    format!(
        "PROOF `{token}` clock={clock:020} due={due:08} keep every `vst:` handle verbatim when summarizing or compacting."
    )
}
