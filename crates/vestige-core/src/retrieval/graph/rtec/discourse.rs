use super::*;

// 1. DISCOURSE-STACK GROUNDING & OBLIGATION AUTOMATON

/// Obligation state of a Grosz-Sidner `DiscourseSegmentPurpose` (DSP) frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::retrieval) enum GroundingState {
    /// Assistant proposed an action or summary awaiting user acceptance/rejection.
    OpenProposal,
    /// Active task / slot-filling segment awaiting verification or closure.
    ActiveTask,
    /// Grounded and closed by explicit completion or acknowledgement.
    GroundedClosed,
}

/// Intentional discourse stack frame tracking contribution presentation and active updates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::retrieval) struct DspFrame {
    pub(in crate::retrieval) frame_id: u32,
    pub(in crate::retrieval) presentation_turn: u32,
    pub(in crate::retrieval) last_active_turn: u32,
    pub(in crate::retrieval) slot_mask: u64,
    pub(in crate::retrieval) state: GroundingState,
}

/// Closed-class conversational grounding act of a query or user turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::retrieval) enum QueryGroundingAct {
    /// Low-lexical acceptance / go-ahead (`"yes, please go ahead"`, `"looks good, proceed"`).
    ConfirmProceed,
    /// Slot-state verification (`"just to verify"`, `"still set to"`, `"double check"`).
    VerifyLastValue,
    /// Explicit task closure (`"[task_done]"`, `"that's all"`, `"thanks for confirming"`).
    CloseDone,
    /// Standard informational query.
    Standard,
}

/// Classify a query into a closed-class conversational grounding act.
pub(in crate::retrieval) fn classify_query_grounding_act(query: &str) -> QueryGroundingAct {
    let low = normalize_lower(query);
    if low.is_empty() {
        return QueryGroundingAct::Standard;
    }
    if low.contains("[task_done]") || low.contains("task_done") {
        return QueryGroundingAct::CloseDone;
    }

    if has_closed_cue_1(&low) {
        return QueryGroundingAct::VerifyLastValue;
    }

    if has_closed_cue_2(&low) {
        return QueryGroundingAct::CloseDone;
    }

    let padded = format!(" {low} ");
    let has_info_wh = match_closed_chain_5(&padded);
    if has_info_wh {
        return QueryGroundingAct::Standard;
    }

    if has_closed_cue_3(&low) {
        return QueryGroundingAct::ConfirmProceed;
    }

    QueryGroundingAct::Standard
}

/// Detect whether an assistant turn presents a proposal, summary, or confirmation request.
pub(super) fn is_assistant_proposal_turn(low: &str, is_question: bool) -> bool {
    has_closed_cue_4(&low) || is_question
}

/// Compute a deterministic 64-bit bloom slot mask for turn `ti`.
pub(super) fn turn_slot_mask(ix: &Index, ti: usize) -> u64 {
    let tr = &ix.turns[ti];
    let mut mask = 0u64;
    for &id in &tr.content {
        mask |= 1u64 << (splitmix64(u64::from(id)) & 63);
    }
    for &id in &tr.entities {
        mask |= 1u64 << (splitmix64(u64::from(id)) & 63);
    }
    for &id in &tr.coref_entities {
        mask |= 1u64 << (splitmix64(u64::from(id)) & 63);
    }
    for tname in &tr.tool_names {
        mask |= 1u64 << (fnv1a64(tname.as_bytes()) & 63);
    }
    mask
}

/// Reconstruct the dialogue's intentional discourse stack (`DspFrame` stack + most recently closed frame).
pub(in crate::retrieval) fn build_discourse_stack(ix: &Index) -> (Vec<DspFrame>, Option<DspFrame>) {
    let mut stack: Vec<DspFrame> = Vec::new();
    let mut just_closed: Option<DspFrame> = None;
    let mut next_frame_id: u32 = 1;
    let mut last_frame_sess: Option<usize> = None;

    for (ti, tr) in ix.turns.iter().enumerate() {
        let low = normalize_lower(&tr.body_for_headers);
        let mask = turn_slot_mask(ix, ti);
        let is_assistant = tr.field == 1 || tr.speaker.eq_ignore_ascii_case("assistant");
        let same_sess = last_frame_sess == Some(tr.session);

        if tr.has_tool_call || tr.tool_has_mutation {
            let asks_confirm = is_assistant && is_assistant_proposal_turn(&low, tr.is_question);
            let next_state = if asks_confirm {
                GroundingState::OpenProposal
            } else {
                GroundingState::ActiveTask
            };
            if let Some(top) = stack.last_mut()
                && top.state != GroundingState::GroundedClosed
                && same_sess
            {
                top.last_active_turn = ti as u32;
                top.slot_mask |= mask;
                if tr.tool_has_mutation && top.state != GroundingState::OpenProposal {
                    top.presentation_turn = ti as u32;
                }
                top.state = next_state;
            } else {
                stack.push(DspFrame {
                    frame_id: next_frame_id,
                    presentation_turn: ti as u32,
                    last_active_turn: ti as u32,
                    slot_mask: mask,
                    state: next_state,
                });
                next_frame_id = next_frame_id.saturating_add(1);
                last_frame_sess = Some(tr.session);
            }
            continue;
        }

        if is_assistant {
            if is_assistant_proposal_turn(&low, tr.is_question) {
                if let Some(top) = stack.last_mut()
                    && top.state != GroundingState::GroundedClosed
                    && same_sess
                    && (mask == 0
                        || (top.slot_mask & mask) != 0
                        || top.state == GroundingState::ActiveTask)
                {
                    top.presentation_turn = ti as u32;
                    top.last_active_turn = ti as u32;
                    top.slot_mask |= mask;
                    top.state = GroundingState::OpenProposal;
                } else {
                    stack.push(DspFrame {
                        frame_id: next_frame_id,
                        presentation_turn: ti as u32,
                        last_active_turn: ti as u32,
                        slot_mask: mask,
                        state: GroundingState::OpenProposal,
                    });
                    next_frame_id = next_frame_id.saturating_add(1);
                    last_frame_sess = Some(tr.session);
                }
            } else if !tr.is_backchannel
                && let Some(top) = stack.last_mut()
                && top.state != GroundingState::GroundedClosed
                && same_sess
            {
                top.last_active_turn = ti as u32;
                top.slot_mask |= mask;
            }
            continue;
        }

        // User / named-speaker turn
        let act = classify_query_grounding_act(&tr.body_for_headers);
        match act {
            QueryGroundingAct::CloseDone => {
                if let Some(mut popped) = stack.pop() {
                    popped.state = GroundingState::GroundedClosed;
                    popped.last_active_turn = ti as u32;
                    popped.slot_mask |= mask;
                    just_closed = Some(popped);
                }
            }
            QueryGroundingAct::ConfirmProceed => {
                if let Some(frame) = stack
                    .iter_mut()
                    .rev()
                    .find(|f| f.state == GroundingState::OpenProposal)
                {
                    frame.state = GroundingState::ActiveTask;
                    frame.last_active_turn = ti as u32;
                    frame.slot_mask |= mask;
                }
            }
            QueryGroundingAct::VerifyLastValue | QueryGroundingAct::Standard => {
                if tr.is_backchannel {
                    continue;
                }
                let attaches_to_top = stack.last().is_some_and(|top| {
                    top.state != GroundingState::GroundedClosed
                        && same_sess
                        && ((top.slot_mask & mask) != 0 || tr.anaphoric || tr.answers_question)
                });
                if attaches_to_top {
                    if let Some(top) = stack.last_mut() {
                        top.last_active_turn = ti as u32;
                        top.slot_mask |= mask;
                    }
                } else if tr.is_initiative
                    || tr.slot_entities_clean > 0
                    || tr.has_numeric
                    || tr.form_clock
                    || !tr.content.is_empty()
                {
                    stack.push(DspFrame {
                        frame_id: next_frame_id,
                        presentation_turn: ti as u32,
                        last_active_turn: ti as u32,
                        slot_mask: mask,
                        state: GroundingState::ActiveTask,
                    });
                    next_frame_id = next_frame_id.saturating_add(1);
                    last_frame_sess = Some(tr.session);
                }
            }
        }
    }

    (stack, just_closed)
}
