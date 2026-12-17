//! Stage 08: C2 seating lane, `rsb_seat_behind`, Rank-1 gatekeeper, Steps 31–38, Pool C/B, peaks, and RST nucleus.

use crate::retrieval::context::RankCtx;
use crate::retrieval::*;

pub(in crate::retrieval) fn run(ctx: &mut RankCtx<'_>) {
    let ix = ctx.ix;
    let q = ctx.q;
    let k = ctx.k;
    let plan = &ctx.plan;
    let _it = &plan.intent;
    let eff_it = &ctx.eff_it;
    let standing_rules = &ctx.standing_rules;
    let s_score = &ctx.s_score;
    let bridge_boost = &ctx.bridge_boost;
    let t_own = &ctx.t_own;
    let t_scene = &ctx.t_scene;
    let t_exact_mask = &ctx.t_exact_mask;
    let turn_ts = &ctx.turn_ts;
    let mut final_turn_indices = std::mem::take(&mut ctx.final_turn_indices);

    // C2 algos lane: slot-1 seat rules, all before RSB (which then seats behind the head).
    if !eff_it.is_event_sequence {
        apply_c2_bullae_numeral_seat(ix, &mut final_turn_indices, &t_scene);
        apply_c2_coverage_margin_seat(ix, &plan, &mut final_turn_indices);
        apply_c2_testimony_seat(ix, &plan, &mut final_turn_indices, &t_scene);
        apply_c2_cross_witness_seat(ix, &plan, &mut final_turn_indices, &t_scene);
        apply_c2_mimamsa_seat(ix, &plan, &mut final_turn_indices, &t_scene);
        apply_c2_dichotomous_key(ix, &plan, &mut final_turn_indices, &t_scene);
        // Pool-fill reallocation: user source with a strict group superset takes a same-session assistant's top-5 seat.
        if !eff_it.assistant_attribution {
            apply_c2_source_superset_realloc(ix, &plan, &mut final_turn_indices, &t_scene);
            apply_c2_unique_group_realloc(ix, &plan, &mut final_turn_indices, &t_scene);
            apply_c2_subsequent_answer_seat(ix, &plan, &mut final_turn_indices, &t_scene);
            // Next-user elaboration: mid-session declarative head yields to the next same-session declarative user already in the top 5 when that follow-up is at least as on-scene.
            if !c2_text_preference(&q.text) {
                apply_c2_elaboration_seat(ix, &plan, &q.text, &mut final_turn_indices, &t_scene);
                // Cross-session opener: mid-session user head yields to a user session-opener already in the top 5 from another session.
                apply_c2_cross_opener_seat(ix, &plan, &q.text, &mut final_turn_indices, &t_scene);
                // Same-session opener: mid-session declarative head yields to the same session's user opener already in the top 5.
                apply_c2_same_opener_seat(ix, &plan, &q.text, &mut final_turn_indices, &t_scene);
                // Queried-speaker reply: in a named-speaker dialogue, an unmentioned speaker's question yields to the next same-session turn by a speaker the query names, already in the top 5.
                apply_c2_queried_speaker_seat(
                    ix,
                    &plan,
                    &q.text,
                    &mut final_turn_indices,
                    &t_scene,
                );
                // Queried-speaker previous: in a named-speaker dialogue, an unmentioned speaker's declarative comment yields to the previous same-session statement by a speaker the query names, already in the top 5.
                apply_c2_queried_speaker_prev_seat(
                    ix,
                    &plan,
                    &q.text,
                    &mut final_turn_indices,
                    &t_scene,
                );
                // Queried-speaker question-head previous: in a named-speaker dialogue, an unmentioned speaker's question yields to the previous same-session turn by a speaker the query names, already in the top 5.
                apply_c2_queried_speaker_qhead_prev_seat(
                    ix,
                    &plan,
                    &q.text,
                    &mut final_turn_indices,
                    &t_scene,
                );
                // Queried-speaker T@5 entry: a declarative turn by a speaker the query names, already in official k outside the top 5, swaps with the last unmentioned named speaker in the top 5.
                apply_c2_queried_speaker_t5_entry(
                    ix,
                    &plan,
                    &q.text,
                    &mut final_turn_indices,
                    &t_scene,
                );
            }
        }
        // Preference source: ReplySource is skipped on assistant_attribution, but "can you recommend..." is tagged that way by a present-tense cue.
        apply_c2_preference_source_seat(ix, &plan, &q.text, &mut final_turn_indices);
    }
    // Wave 3.2: Owen-Shapley Coalitional Speaker-Attribution Core (pre-RSB & pre-gatekeeper).
    if !eff_it.is_event_sequence && !eff_it.assistant_attribution && !c2_text_preference(&q.text) {
        crate::retrieval::seating::owen_shapley_attr_q16::apply_stage08_owen_shapley_attr_seat(
            ix,
            &plan,
            &q.text,
            t_exact_mask,
            crate::retrieval::rank::context::Q16Scores(t_scene),
            &mut final_turn_indices,
        );
    }
    // RSB: the retrieved turn is the symptom. Seat its structural cause
    // immediately after it. The cause can share no words with the query.
    // Never in front of the symptom. A full window does not grow.
    if !eff_it.is_event_sequence {
        rsb_seat_behind(ix, &mut final_turn_indices, k);
    }
    // Rank-1 gatekeeper v2.
    rank1_gatekeeper_keep_rsb_head(ix, &q.text, &mut final_turn_indices, &t_scene);
    // Queried-speaker T@5 entry, after the gatekeeper.
    if !eff_it.is_event_sequence && !eff_it.assistant_attribution && !c2_text_preference(&q.text) {
        apply_c2_queried_speaker_t5_entry(ix, &plan, &q.text, &mut final_turn_indices, &t_scene);
        // Same-session user T@5 entry: a user opener or later turn from a session already in the top 5, already in official k, swaps with the last assistant in the top 5.
        apply_c2_same_session_user_t5_entry(ix, &plan, &q.text, &mut final_turn_indices, &t_scene);
        // Cross-session user-opener T@5 entry: a user opener from a session not yet in the top 5, already in official k, swaps with the last non-unique assistant that is not the head's next turn.
        apply_c2_cross_session_user_t5_entry(ix, &plan, &q.text, &mut final_turn_indices, &t_scene);
        // Queried-speaker first-in-session seat: an unmentioned speaker at slot 1 yields to a named speaker's first utterance in its session, already in the top 5.
        apply_c2_queried_speaker_first_seat(ix, &plan, &q.text, &mut final_turn_indices, &t_scene);
        // Queried-speaker first-in-session T@5 entry: a named speaker's first utterance in its session, already in official k outside the top 5, swaps with the last unmentioned named speaker.
        apply_c2_queried_speaker_first_t5_entry(
            ix,
            &plan,
            &q.text,
            &mut final_turn_indices,
            &t_scene,
        );
        // Queried-speaker first-in-session seat, again, after #23.
        apply_c2_queried_speaker_first_seat(ix, &plan, &q.text, &mut final_turn_indices, &t_scene);
    }
    // Subsequent-answer seat, again, after the gatekeeper.
    if !eff_it.is_event_sequence && !eff_it.assistant_attribution {
        apply_c2_subsequent_answer_seat(ix, &plan, &mut final_turn_indices, &t_scene);
    }
    // Cross-session opener-pair seat: a user opener at slot 1 yields to another session's user opener already in the top 5 whose immediately following assistant reply is also already in the top 5, when that opener is at least as on-scene.
    if !eff_it.is_event_sequence && !eff_it.assistant_attribution && !c2_text_preference(&q.text) {
        apply_c2_cross_opener_pair_seat(ix, &plan, &q.text, &mut final_turn_indices, &t_scene);
        // Answered-opener declarative seat: a user question opener at slot 1 whose assistant reply is already in the top 5 yields to another session's declarative user opener already in the top 5, when that opener is at least as on-scene.
        apply_c2_answered_opener_decl_seat(ix, &plan, &q.text, &mut final_turn_indices, &t_scene);
        // Solo earlier-opener seat: a lone user opener at slot 1 (no other turn from that session in the top 5) yields to an earlier user opener from a different session already in the top 5, when that opener is at least as on-scene.
        apply_c2_solo_earlier_opener_seat(ix, &plan, &q.text, &mut final_turn_indices, &t_scene);
        // Pool opener T@10 entry: a user opener in the scene-ranked pool, not already in the official k, takes the official-k seat of the last non-unique tail assistant whose session still has a user in the official k, when that opener is at least as on-scene.
        apply_c2_pool_opener_t10_entry(ix, &plan, &q.text, &mut final_turn_indices, &t_scene);
        // Same-session opener T@5 entry: a user opener already in official k, from a session already represented in the top 5 by an assistant, swaps with the last same-session assistant in the top 5.
        apply_c2_same_session_opener_t5_entry(
            ix,
            &plan,
            &q.text,
            &mut final_turn_indices,
            &t_scene,
        );
        // Pool mentioned-speaker T@10 entry: a mentioned-speaker turn in the scene-ranked pool, not already in official k, takes the official-k seat of the last unmentioned named speaker in the tail, when that turn is at least as on-scene.
        apply_c2_pool_mentioned_t10_entry(ix, &plan, &q.text, &mut final_turn_indices, &t_scene);
        // Queried-speaker T@5 entry again after #32, so a mentioned declarative that the pool T@10 entry just seated into official k can still enter the top 5.
        apply_c2_queried_speaker_t5_entry(ix, &plan, &q.text, &mut final_turn_indices, &t_scene);
        // Late opener T@5 entry: a user opener already in official k, from a session already in the top 5, swaps with the last top-5 assistant of any session.
        apply_c2_late_opener_t5_entry(ix, &plan, &q.text, &mut final_turn_indices, &t_scene);
        // Head-session opener T@5 entry: the opener of slot 1's session, already in official k, swaps with the least on-scene top-5 user from another session when at least as on-scene.
        apply_c2_head_session_opener_t5_entry(
            ix,
            &plan,
            &q.text,
            &mut final_turn_indices,
            &t_scene,
        );
        // Session substitution T@5 entry: the most on-scene official-k user from a session outside the top 5 swaps with the weakest top-5 user when that user is a declarative at most C2_XWITNESS_RATIO of its scene.
        apply_c2_session_substitution_t5_entry(
            ix,
            &plan,
            &q.text,
            &mut final_turn_indices,
            &t_scene,
        );
        // Pool session substitution T@10 entry: the most on-scene pool user from a session with no official-k seat replaces the weakest official-k tail turn when that turn is a declarative at most C2_XWITNESS_RATIO of its scene.
        apply_c2_pool_session_substitution_t10_entry(
            ix,
            &plan,
            &q.text,
            &mut final_turn_indices,
            &t_scene,
        );
        // Session substitution T@5 entry again after #37, so a pool user that #37 just seated into official k can still enter the top 5.
        apply_c2_session_substitution_t5_entry(
            ix,
            &plan,
            &q.text,
            &mut final_turn_indices,
            &t_scene,
        );
        // Mentioned-declarative session-mate T@5 entry: in a named-speaker dialogue, a mentioned speaker's declarative from a top-5 session swaps with the weakest top-5 declarative (at most C2_XWITNESS_RATIO of its scene, never from an earlier session).
        apply_c2_mentioned_session_mate_t5_entry(
            ix,
            &plan,
            &q.text,
            &mut final_turn_indices,
            &t_scene,
        );
        // Episode-run edge T@10 entry: the pool turn just before / after two back-to-back official-k turns of one session takes the tail seat of the least on-scene lone-session turn (at least as on-scene, never an earlier session).
        apply_c2_episode_run_edge_t10_entry(ix, &plan, &q.text, &mut final_turn_indices, &t_scene);
        // Episode-run edge T@5 entry: the edge of two back-to-back top-5 turns takes the slot of the least on-scene lone-session, non-opener top-5 turn (at least as on-scene, never an earlier session).
        apply_c2_episode_run_edge_t5_entry(ix, &plan, &q.text, &mut final_turn_indices, &t_scene);
        // Neighbor-pair T@5 entry: in named dialogues, the official-k tail neighbor of a top-5 turn swaps with the least on-scene lone-session, non-opener top-5 turn (at least as on-scene, never an earlier session).
        apply_c2_neighbor_pair_t5_entry(ix, &plan, &q.text, &mut final_turn_indices, &t_scene);
    }
    // Assistant-reply T@5 entry, for assistant-attribution questions only (outside the C2 skip above): the official-k assistant reply to a top-5 user turn swaps with the least on-scene other top-5 user turn (at most as on-scene, never from an earlier session, S@5 kept).
    if !eff_it.is_event_sequence && eff_it.assistant_attribution {
        apply_c2_assistant_reply_t5_entry(ix, &plan, &q.text, &mut final_turn_indices, &t_scene);
        // Unseated-session opener T@10 entry (assistant-attribution only): the most on-scene declarative opener of a session with no official-k seat takes the tail seat of the least on-scene lone-session turn (at least as on-scene, never an earlier session).
        apply_c2_attribution_unseated_opener_t10_entry(
            ix,
            &plan,
            &q.text,
            &mut final_turn_indices,
            &t_scene,
        );
        // Exchequer split tally: for assistant-attribution questions, an assistant turn whose own groups and the user turn it answers are complementary halves takes slot 1 when that pair covers the incumbent.
        apply_c2_step31_exchequer_split(ix, &plan, &q.text, &mut final_turn_indices, &t_scene);
    }
    // Step 32 trial balance.
    apply_c2_step32_trial_balance(ix, &plan, &mut final_turn_indices, &t_scene);
    // Step 33 triangulation.
    apply_c2_step33_triangulation(
        ix,
        &plan,
        &mut final_turn_indices,
        &t_own,
        &s_score,
        &bridge_boost,
    );
    // Step 34 Bertillonage.
    apply_c2_step34_bertillonage(ix, &q.text, &mut final_turn_indices, &t_scene);
    // Step 35 Mill's method of agreement.
    apply_c2_step35_mill_agreement(ix, &plan, &mut final_turn_indices, &t_scene);
    // Step 36 Antaranga-bahiranga.
    apply_c2_step36_antaranga(
        ix,
        &q.text,
        &mut final_turn_indices,
        &t_own,
        &t_scene,
        &s_score,
        &bridge_boost,
    );
    // Step 37 Kalevala parallelism.
    apply_c2_step37_kalevala(ix, &q.text, &mut final_turn_indices);
    // Step 38 Hermeneutic circle.
    apply_c2_step38_hermeneutic(ix, &q.text, &mut final_turn_indices, &t_own);
    // Pool C session-key opener.
    apply_c2_pool_c_session_opener_seat(ix, &plan, &q.text, &mut final_turn_indices, &t_scene);
    // Absent session key.
    apply_c2_pool_c_absent_session_key(ix, &plan, &q.text, &mut final_turn_indices, &t_scene);
    // Pool-B standing-rule seat.
    apply_c2_pool_b_standing_seat(
        ix,
        &plan,
        &q.text,
        &standing_rules,
        &mut final_turn_indices,
        &t_own,
    );
    // Buried lexical peak.
    apply_c2_buried_lexical_peak(ix, &mut final_turn_indices, &t_scene, &t_own, &turn_ts, k);
    // Anaphoric tail.
    apply_c2_anaphoric_tail(ix, &mut final_turn_indices, &t_own);
    // Unseated session peak.
    apply_c2_unseated_session_peak(ix, &mut final_turn_indices, &t_own, k);
    // #810: Stede RST Nucleus/Satellite preference at Rank 1 (0..5 membership unchanged)
    crate::retrieval::seating::apply_rst_nucleus_preference(
        ix,
        &mut final_turn_indices,
        &t_scene,
        &t_exact_mask,
    );

    ctx.final_turn_indices = final_turn_indices;
}
