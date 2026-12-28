use super::*;

// 3. INCREMENTAL RUN-TIME EVENT CALCULUS (RTEC) + AGM ENTRENCHMENT CLIPPING

/// Maximal inertial fluent interval `[t_start, t_end)` for a `(slot_hash, value_hash)` state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::retrieval) struct FluentInterval {
    pub(in crate::retrieval) slot_hash: u64,
    pub(in crate::retrieval) value_hash: u64,
    pub(in crate::retrieval) t_start: i64,
    /// `None` means the fluent is currently active (unclipped).
    pub(in crate::retrieval) t_end: Option<i64>,
    pub(in crate::retrieval) source_turn: u32,
    /// Epistemic entrenchment in `Q16.16` (`1.0 ..= 4.0`).
    pub(in crate::retrieval) entrenchment: i64,
}

/// Apply an incremental RTEC + AGM epistemic-entrenchment update to the fluent interval log.
pub(in crate::retrieval) fn apply_rtec_update(
    intervals: &mut Vec<FluentInterval>,
    new_f: FluentInterval,
) {
    if let Some(prev) = intervals
        .iter_mut()
        .rev()
        .find(|f| f.slot_hash == new_f.slot_hash && f.t_end.is_none())
    {
        if new_f.value_hash == prev.value_hash {
            prev.entrenchment = prev.entrenchment.max(new_f.entrenchment);
            return;
        }
        // AGM contraction by epistemic entrenchment + Katsuno-Mendelzon world update: An unconfirmed assistant suggestion (1.0) never clips a user assertion or higher (2.0+).
        if new_f.entrenchment >= prev.entrenchment
            || (new_f.t_start > prev.t_start && new_f.entrenchment >= ENTRENCH_ASSERTION_Q16)
        {
            prev.t_end = Some(new_f.t_start);
            intervals.push(new_f);
        }
    } else {
        intervals.push(new_f);
    }
}

/// Monotonic effective timestamp for turn `ti` (falls back to dialogue-order seconds if unset).
pub(super) fn effective_turn_ts(ix: &Index, ti: usize) -> i64 {
    let tr = &ix.turns[ti];
    let sts = ix.session_ts.get(tr.session).copied().unwrap_or(0);
    let local_pos = ix
        .session_turns
        .get(tr.session)
        .and_then(|v| v.iter().position(|&x| x == ti))
        .unwrap_or(0) as i64;
    if sts > 0 {
        sts.saturating_add(local_pos.saturating_mul(15))
    } else {
        ((ti as i64) + 1).saturating_mul(60)
    }
}

/// Detect closed-class aspectual revision / state-update cues in normalized text.
pub(super) fn has_closed_class_revision_cue(low: &str) -> bool {
    const REVISION_CUES: &[&str] = &[
        "switched to ",
        "switching to ",
        "changed to ",
        "changing to ",
        "updated to ",
        "moved to ",
        "migrated to ",
        "upgraded to ",
        "replaced ",
        "instead of ",
        "no longer ",
        "not anymore",
        "changed my mind",
        "now set to ",
        "actually,",
        "actually ",
        "as of now",
        "from now on",
        "dropped to ",
        "increased to ",
        "reduced to ",
        "raised to ",
        "bumped to ",
        "switch ",
        "change ",
        "update ",
    ];
    REVISION_CUES.iter().any(|c| low.contains(c))
}

/// Deterministic lowest-DF content token ID in turn `ti` (tie-broken by vocab ID).
pub(super) fn rarest_turn_slot_token(ix: &Index, ti: usize) -> Option<(u32, u64)> {
    let tr = &ix.turns[ti];
    let mut best: Option<(u32, u32)> = None;
    for &id in &tr.content {
        let Some(name) = ix.vocab.names.get(id as usize) else {
            continue;
        };
        if !is_content(name) || name.starts_with("__") || name.starts_with('\u{1}') {
            continue;
        }
        let df = ix.s_stats.df.get(&id).copied().unwrap_or(1).max(1);
        match best {
            None => best = Some((df, id)),
            Some((bdf, bid)) if df < bdf || (df == bdf && id < bid) => best = Some((df, id)),
            _ => {}
        }
    }
    best.map(|(_, id)| {
        let name = ix.vocab.names[id as usize].as_str();
        (id, fnv1a64(name.as_bytes()))
    })
}

/// Extract structured `key=value` / `key: value` pairs from tool-call receipts (pure punctuation grammar).
pub(super) fn extract_tool_kv_pairs(text: &str) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let low = normalize_lower(text);
    for seg in low.split(|c: char| matches!(c, ',' | ';' | '(' | ')' | '{' | '}' | '[' | ']')) {
        let trimmed = seg.trim();
        let pair = trimmed.split_once('=').or_else(|| trimmed.split_once(':'));
        let Some((raw_k, raw_v)) = pair else {
            continue;
        };
        let k = raw_k
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '_')
            .trim();
        let v = raw_v
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '.' && c != '-')
            .trim();
        if k.len() >= 2 && !v.is_empty() && is_content(k) {
            out.push((fnv1a64(k.as_bytes()), fnv1a64(v.as_bytes())));
        }
    }
    out
}

/// Extract closed-class copula / assignment / revision `(slot_hash, value_hash)` bindings from tokens.
pub(super) fn extract_syntactic_slot_values(tokens: &[String]) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let n = tokens.len();

    let is_value_atom = |w: &str| -> bool {
        matches!(
            w,
            "no" | "yes" | "not" | "none" | "true" | "false" | "off" | "on"
        ) || w.bytes().any(|b| b.is_ascii_digit())
            || is_content(w)
    };

    for i in 0..n {
        let w = tokens[i].as_str();

        // Pattern 1: `<verb_rev> <slot> to <val>` (e.g. `"switch insurance to no"`)
        if in_closed_set_1(w) && i + 3 < n {
            let mut slot_pos = i + 1;
            if matches!(
                tokens[slot_pos].as_str(),
                "the" | "my" | "our" | "their" | "its"
            ) && slot_pos + 3 < n
            {
                slot_pos += 1;
            }
            if slot_pos + 2 < n
                && tokens[slot_pos + 1] == "to"
                && is_content(&tokens[slot_pos])
                && is_value_atom(&tokens[slot_pos + 2])
            {
                let sh = fnv1a64(tokens[slot_pos].as_bytes());
                let vh = fnv1a64(tokens[slot_pos + 2].as_bytes());
                out.push((sh, vh));
                continue;
            }
            if slot_pos + 3 < n
                && tokens[slot_pos + 2] == "to"
                && is_content(&tokens[slot_pos + 1])
                && is_value_atom(&tokens[slot_pos + 3])
            {
                let sh = fnv1a64(tokens[slot_pos + 1].as_bytes());
                let vh = fnv1a64(tokens[slot_pos + 3].as_bytes());
                out.push((sh, vh));
                continue;
            }
        }

        // Pattern 2: `<slot> [is|was|are|were] [still|now] (set|switched|changed|updated|moved|migrated|upgraded|dropped|increased|reduced|raised|bumped) to <val>`
        if matches!(
            w,
            "set"
                | "switched"
                | "changed"
                | "updated"
                | "moved"
                | "migrated"
                | "upgraded"
                | "dropped"
                | "increased"
                | "reduced"
                | "raised"
                | "bumped"
        ) && i >= 1
            && i + 2 < n
            && tokens[i + 1] == "to"
            && is_value_atom(&tokens[i + 2])
        {
            let mut slot_idx = i - 1;
            while slot_idx > 0
                && matches!(
                    tokens[slot_idx].as_str(),
                    "is" | "was" | "are" | "were" | "be" | "been" | "still" | "now" | "currently"
                )
            {
                slot_idx -= 1;
            }
            if is_content(&tokens[slot_idx]) {
                let sh = fnv1a64(tokens[slot_idx].as_bytes());
                let vh = fnv1a64(tokens[i + 2].as_bytes());
                out.push((sh, vh));
                continue;
            }
        }

        // Pattern 3: `<slot> (is|was|are|were|became) <val>` (skipping passive participles handled by Pattern 2)
        if matches!(w, "is" | "was" | "are" | "were" | "became") && i >= 1 && i + 1 < n {
            let slot_tok = tokens[i - 1].as_str();
            if is_content(slot_tok) {
                let mut val_idx = i + 1;
                if matches!(
                    tokens[val_idx].as_str(),
                    "now" | "currently" | "still" | "a" | "an" | "the"
                ) && val_idx + 1 < n
                {
                    val_idx += 1;
                }
                let is_participle_to = val_idx + 1 < n
                    && tokens[val_idx + 1] == "to"
                    && matches!(
                        tokens[val_idx].as_str(),
                        "set"
                            | "switched"
                            | "changed"
                            | "updated"
                            | "moved"
                            | "migrated"
                            | "upgraded"
                            | "dropped"
                            | "increased"
                            | "reduced"
                            | "raised"
                            | "bumped"
                    );
                if !is_participle_to && is_value_atom(&tokens[val_idx]) {
                    let sh = fnv1a64(slot_tok.as_bytes());
                    let vh = fnv1a64(tokens[val_idx].as_bytes());
                    out.push((sh, vh));
                }
            }
        }
    }

    out
}

/// Hash distinctive value signature (digits, polarity atoms, non-slot content tokens) for fallback fluent binding.
pub(super) fn turn_value_signature_hash(tokens: &[String], exclude_slot_hash: u64) -> u64 {
    let mut acc: u64 = 0xcbf2_9ce4_8422_2325;
    let mut any = false;
    for tok in tokens {
        let is_sig = tok.bytes().any(|b| b.is_ascii_digit())
            || matches!(
                tok.as_str(),
                "no" | "yes" | "not" | "none" | "never" | "false" | "true"
            )
            || is_content(tok);
        if !is_sig {
            continue;
        }
        let h = fnv1a64(tok.as_bytes());
        if h == exclude_slot_hash {
            continue;
        }
        acc ^= h;
        acc = acc.wrapping_mul(0x0100_0000_01b3);
        any = true;
    }
    if any {
        acc
    } else {
        exclude_slot_hash ^ 0x55aa_55aa
    }
}

/// Build the full dialog-wide RTEC inertial fluent interval log with AGM epistemic entrenchment.
pub(in crate::retrieval) fn build_rtec_fluents(ix: &Index) -> Vec<FluentInterval> {
    let mut intervals: Vec<FluentInterval> = Vec::new();
    let mut turn_primary_slot: Vec<Option<u64>> = vec![None; ix.turns.len()];

    for (ti, tr) in ix.turns.iter().enumerate() {
        if tr.is_question || tr.is_backchannel || (tr.modality_mask & 0x04) != 0 {
            continue;
        }
        let t_start = effective_turn_ts(ix, ti);
        let low = normalize_lower(&tr.body_for_headers);
        let tokens = raw_tokens(&tr.body_for_headers);
        let has_rev = has_closed_class_revision_cue(&low);
        let is_assistant = tr.field == 1 || tr.speaker.eq_ignore_ascii_case("assistant");

        let entrenchment = if !tr.supersedes_turns.is_empty() || (!is_assistant && has_rev) {
            ENTRENCH_CORRECTION_Q16
        } else if tr.tool_has_mutation {
            ENTRENCH_TOOL_MUTATION_Q16
        } else if !is_assistant {
            ENTRENCH_ASSERTION_Q16
        } else {
            ENTRENCH_SUGGESTION_Q16
        };

        let mut emitted_slots: Vec<u64> = Vec::new();

        // Path A: Verified `supersedes_turns` backward state-revision edges.
        for &old_ti in &tr.supersedes_turns {
            if old_ti >= ti {
                continue;
            }
            let shared_slot = ix.turns[old_ti]
                .content
                .iter()
                .filter(|id| tr.content.contains(id))
                .filter_map(|&id| {
                    let name = ix.vocab.names.get(id as usize)?;
                    is_content(name).then(|| {
                        let df = ix.s_stats.df.get(&id).copied().unwrap_or(1).max(1);
                        (df, id, fnv1a64(name.as_bytes()))
                    })
                })
                .min_by_key(|&(df, id, _)| (df, id))
                .map(|(_, _, sh)| sh)
                .or_else(|| turn_primary_slot.get(old_ti).copied().flatten());

            if let Some(sh) = shared_slot {
                let vh =
                    turn_value_signature_hash(&tokens, sh) ^ ((ti as u64).wrapping_mul(0x9e37));
                apply_rtec_update(
                    &mut intervals,
                    FluentInterval {
                        slot_hash: sh,
                        value_hash: vh,
                        t_start,
                        t_end: None,
                        source_turn: ti as u32,
                        entrenchment: ENTRENCH_CORRECTION_Q16,
                    },
                );
                emitted_slots.push(sh);
            }
        }

        // Path B: Structured tool-call key/value mutations.
        if tr.has_tool_call || tr.tool_has_mutation {
            let tool_ent = if tr.tool_has_mutation {
                ENTRENCH_TOOL_MUTATION_Q16
            } else {
                ENTRENCH_SUGGESTION_Q16
            };
            for (sh, vh) in extract_tool_kv_pairs(&tr.body_for_headers) {
                apply_rtec_update(
                    &mut intervals,
                    FluentInterval {
                        slot_hash: sh,
                        value_hash: vh,
                        t_start,
                        t_end: None,
                        source_turn: ti as u32,
                        entrenchment: tool_ent,
                    },
                );
                emitted_slots.push(sh);
            }
        }

        // Path C: Closed-class syntactic slot-value assertions & revisions.
        for (sh, vh) in extract_syntactic_slot_values(&tokens) {
            if emitted_slots.contains(&sh) {
                continue;
            }
            apply_rtec_update(
                &mut intervals,
                FluentInterval {
                    slot_hash: sh,
                    value_hash: vh,
                    t_start,
                    t_end: None,
                    source_turn: ti as u32,
                    entrenchment,
                },
            );
            emitted_slots.push(sh);
        }

        // Path D: Fallback anchor binding on lowest-DF content noun for declarative updates/assertions.
        if let Some((_id, sh)) = rarest_turn_slot_token(ix, ti) {
            if turn_primary_slot[ti].is_none() {
                turn_primary_slot[ti] = Some(sh);
            }
            let substantive = has_rev
                || tr.has_numeric
                || tr.form_digit
                || tr.slot_entities_clean > 0
                || tr.tool_has_mutation;
            if substantive && !emitted_slots.contains(&sh) {
                let vh = turn_value_signature_hash(&tokens, sh);
                apply_rtec_update(
                    &mut intervals,
                    FluentInterval {
                        slot_hash: sh,
                        value_hash: vh,
                        t_start,
                        t_end: None,
                        source_turn: ti as u32,
                        entrenchment,
                    },
                );
            }
        }
    }

    intervals
}
