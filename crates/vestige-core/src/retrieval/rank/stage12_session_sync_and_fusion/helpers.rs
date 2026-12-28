use super::*;

pub(super) fn build_running_epoch_dates(ix: &Index) -> (Vec<i64>, Vec<usize>) {
    let ns = ix.session_turns.len();
    let mut eff_ts = vec![0i64; ns];
    let mut epoch_offset = vec![0usize; ns];
    let mut last_ts = 0i64;
    let mut last_dated_si = 0usize;
    for (si, (&ts, (ets, eoff))) in ix
        .session_ts
        .iter()
        .zip(eff_ts.iter_mut().zip(epoch_offset.iter_mut()))
        .enumerate()
    {
        if ts > 0 {
            last_ts = ts;
            last_dated_si = si;
        }
        *ets = last_ts;
        *eoff = si.saturating_sub(last_dated_si);
    }
    (eff_ts, epoch_offset)
}

pub(super) fn evict_session_slot_to_5(sessions: &mut Vec<usize>, slot: usize, incoming: usize) {
    if let Some(&evicted) = sessions.get(slot) {
        if let Some(cell) = sessions.get_mut(slot) {
            *cell = incoming;
        }
        let ins5 = 5.min(sessions.len());
        sessions.insert(ins5, evicted);
    }
}

pub(super) fn replace_session_slot_to_5(
    sessions: &mut Vec<usize>,
    slot: usize,
    incoming: usize,
    remove_first: bool,
    k: usize,
) {
    if remove_first && let Some(pos) = sessions.iter().position(|&s| s == incoming) {
        sessions.remove(pos);
    }
    if let Some(&evicted) = sessions.get(slot) {
        if let Some(cell) = sessions.get_mut(slot) {
            *cell = incoming;
        }
        if !sessions.contains(&evicted) {
            let ins5 = 5.min(sessions.len());
            sessions.insert(ins5, evicted);
        }
    }
    if sessions.len() > k.max(5) {
        sessions.truncate(k.max(5));
    }
}

#[inline]
pub(super) fn bare_vocab_name(ix: &Index, id: u32) -> &str {
    ix.vocab.names.get(id as usize).map_or("", |nm| {
        nm.strip_prefix("\u{1}stem:").unwrap_or(nm.as_str())
    })
}

pub(super) fn corpus_has_named_speakers(ix: &Index) -> bool {
    ix.turns
        .iter()
        .take(NAMED_SPEAKER_PREFIX)
        .any(|t| !t.speaker.is_empty() && t.speaker != "user" && t.speaker != "assistant")
}
