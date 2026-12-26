use super::*;

/// Extract closed-class `<CapAgent> ... to the <Place>`, `<CapAgent> ... the <Obj>`, `"The <X> is <cardinal_dir> of the <Y>"`, and `<Cap1> <verb> the <Obj> to <Cap2>` events.
pub(super) fn extract_spatial_events(raw_prose: &str, turn: usize, out: &mut Vec<SpatialEvent>) {
    for raw_sent in raw_prose.split(['.', '!', '?', '\n']) {
        let sent = strip_leading_ordinal(raw_sent).trim();
        if sent.is_empty() {
            continue;
        }
        let cased = cased_word_tokens(sent);
        if !(4..=16).contains(&cased.len()) {
            continue;
        }
        let lowers: Vec<String> = cased.iter().map(|t| norm_lower(t)).collect();
        let n = lowers.len();
        let low0 = lowers[0].clone();

        // Pattern 0A (Compass): `"The <lhs> is <cardinal_dir> of the <rhs>"`
        if n == 7
            && low0 == "the"
            && lowers[2] == "is"
            && lowers[4] == "of"
            && lowers[5] == "the"
            && !cased[1..].iter().any(|t| starts_upper(t))
            && crate::wordnet::opposite_cardinal_direction(&lowers[3]).is_some()
        {
            out.push(SpatialEvent::Compass {
                turn,
                lhs: lowers[1].clone(),
                dir: lowers[3].clone(),
                rhs: lowers[6].clone(),
            });
            continue;
        }

        // Sentence-initial proper name `<Agent>` (not a determiner/pronoun)
        if !starts_upper(cased[0]) || cased[0].len() < 3 {
            continue;
        }
        if in_closed_set_1(low0.as_str()) {
            continue;
        }

        // Pattern 0B (Trivalent Transfer): `<CapAgent1> <verb> "the" <obj> "to" <CapAgent2>`
        if n == 6
            && !starts_upper(cased[1])
            && lowers[2] == "the"
            && !starts_upper(cased[3])
            && lowers[4] == "to"
            && starts_upper(cased[5])
            && cased[5].len() >= 3
        {
            out.push(SpatialEvent::Transfer {
                turn,
                giver: low0,
                obj: lowers[3].clone(),
                recipient: lowers[5].clone(),
            });
            continue;
        }

        // Reject if any inner word (except pos 0) is capitalized, so book clauses with multiple proper nouns skip
        if cased[1..].iter().any(|t| starts_upper(t)) {
            continue;
        }

        // Pattern 1: `<Agent> [1..3 words] "to" "the" <Place>`
        if n >= 5 && lowers[n - 3] == "to" && lowers[n - 2] == "the" && (2..=4).contains(&(n - 3)) {
            out.push(SpatialEvent::Move {
                turn,
                agent: low0,
                place: lowers[n - 1].clone(),
            });
            continue;
        }

        // Pattern 1A: `<Agent> [1..3 words] "to" "the" <Place> "carrying" "the" <Obj>`
        if n >= 8
            && lowers[n - 3] == "carrying"
            && lowers[n - 2] == "the"
            && lowers[n - 6] == "to"
            && lowers[n - 5] == "the"
            && (2..=4).contains(&(n - 6))
        {
            out.push(SpatialEvent::Move {
                turn,
                agent: low0.clone(),
                place: lowers[n - 4].clone(),
            });
            out.push(SpatialEvent::Interact {
                turn,
                agent: low0,
                obj: lowers[n - 1].clone(),
                explicit_release: false,
                explicit_acquire: true,
            });
            continue;
        }

        // Pattern 1B: `<Agent> [1..2 words] "the" <Obj> ("in"|"at"|"on"|"from") "the" <Place> ["before" ("leaving"|"going") ("to"|"for") "the" <NextPlace>]`
        if let Some(the_pos) = (2..=3usize).find(|&p| p + 4 < n && lowers[p] == "the") {
            let prep = lowers[the_pos + 2].as_str();
            if matches!(prep, "in" | "at" | "on" | "from")
                && lowers[the_pos + 3] == "the"
                && !matches!(
                    lowers[the_pos - 1].as_str(),
                    "to" | "in" | "at" | "on" | "of"
                )
            {
                let place_pos = the_pos + 4;
                let next_place = if place_pos + 1 == n {
                    Some(None)
                } else if place_pos + 6 == n
                    && lowers[place_pos + 1] == "before"
                    && matches!(lowers[place_pos + 2].as_str(), "leaving" | "going")
                    && matches!(lowers[place_pos + 3].as_str(), "to" | "for")
                    && lowers[place_pos + 4] == "the"
                {
                    Some(Some(lowers[place_pos + 5].clone()))
                } else {
                    None
                };
                if let Some(opt_next) = next_place {
                    let has_up = lowers[1..the_pos].iter().any(|w| w == "up");
                    let has_down = lowers[1..the_pos].iter().any(|w| w == "down");
                    let explicit_acquire = prep == "from" || has_up;
                    let explicit_release = !explicit_acquire && (has_down || opt_next.is_some());
                    out.push(SpatialEvent::Move {
                        turn,
                        agent: low0.clone(),
                        place: lowers[place_pos].clone(),
                    });
                    out.push(SpatialEvent::Interact {
                        turn,
                        agent: low0.clone(),
                        obj: lowers[the_pos + 1].clone(),
                        explicit_release,
                        explicit_acquire,
                    });
                    if let Some(nxt_pl) = opt_next {
                        out.push(SpatialEvent::Move {
                            turn,
                            agent: low0,
                            place: nxt_pl,
                        });
                    }
                    continue;
                }
            }
        }

        // Pattern 2: `<Agent> [1..2 words] "the" <Obj> ["there"]` (no `"to"` before `"the"`)
        let (the_pos, obj_pos) = if n >= 4 && lowers[n - 2] == "the" {
            (n - 2, n - 1)
        } else if n >= 5 && lowers[n - 1] == "there" && lowers[n - 3] == "the" {
            (n - 3, n - 2)
        } else {
            continue;
        };
        if !(2..=3).contains(&the_pos)
            || lowers[the_pos - 1] == "to"
            || lowers[the_pos - 1] == "in"
            || lowers[the_pos - 1] == "at"
            || lowers[the_pos - 1] == "on"
            || lowers[the_pos - 1] == "of"
        {
            continue;
        }
        let explicit_release = lowers[1..the_pos].iter().any(|w| w == "down");
        let explicit_acquire = lowers[1..the_pos].iter().any(|w| w == "up");
        out.push(SpatialEvent::Interact {
            turn,
            agent: low0,
            obj: lowers[obj_pos].clone(),
            explicit_release,
            explicit_acquire,
        });
    }
}

/// Build the Torrens Title Register and Spatial Possession Event Log at ingest time.
pub(in crate::retrieval) fn build_torrens_and_spatial_index(
    turn_prose_cache: &[String],
    turns: &[TurnIx],
) -> (Vec<TorrensRecord>, Vec<bool>, Vec<SpatialEvent>) {
    let nt = turns.len();
    let mut records: Vec<TorrensRecord> = Vec::new();
    let mut torrens_superseded = vec![false; nt];
    let mut title_holder: BTreeMap<u64, (usize, String)> = BTreeMap::new();
    let mut spatial_events: Vec<SpatialEvent> = Vec::new();

    for ti in 0..nt {
        let t = &turns[ti];
        if t.field != 0 || t.is_backchannel {
            continue;
        }
        let prose = match turn_prose_cache.get(ti) {
            Some(s) => s.as_str(),
            None => continue,
        };
        extract_spatial_events(prose, ti, &mut spatial_events);

        if t.is_question || t.is_standing_policy {
            continue;
        }
        if let Some(mut rec) = parse_torrens_sentence(prose, ti) {
            // Scope functional keys per named speaker in multi-party chats so Speaker A never supersedes Speaker B:
            if !t.speaker.is_empty() && t.speaker != "user" && t.speaker != "assistant" {
                let mut sp_key = t.speaker.to_ascii_lowercase().into_bytes();
                sp_key.push(b':');
                sp_key.extend_from_slice(&rec.key_hash.to_le_bytes());
                rec.key_hash = fnv1a_u64(&sp_key);
            }
            if let Some((prev_ti, prev_val)) = title_holder.get(&rec.key_hash) {
                if *prev_ti < ti
                    && turns[*prev_ti].session <= t.session
                    && *prev_val != rec.val_phrase
                {
                    torrens_superseded[*prev_ti] = true;
                }
            }
            title_holder.insert(rec.key_hash, (ti, rec.val_phrase.clone()));
            records.push(rec);
        }
    }

    (records, torrens_superseded, spatial_events)
}

/// Score alignment in Q16.16 between a live Torrens record's predicate and remaining query relation cues, returning `(score_q16, newly_consumed_stem_mask)`.
pub(super) fn score_predicate_match_masked_q16(
    rec: &TorrensRecord,
    q_stems: &[String],
    used_mask: u64,
    q_phrase_links: &[(String, u64)],
    q_expanded: &[(String, u64)],
) -> (u64, u64) {
    let mut score: u64 = 0;
    let mut new_mask = used_mask;
    for ps in &rec.pred_stems {
        for (idx, qs) in q_stems.iter().take(64).enumerate() {
            let bit = 1u64 << idx;
            if (new_mask & bit) != 0 {
                continue;
            }
            if qs == ps {
                score = score.saturating_add(Q16 * 3);
                new_mask |= bit;
                break;
            }
            if ps.len() >= 5
                && qs.len() >= 5
                && (ps.starts_with(qs.as_str()) || qs.starts_with(ps.as_str()))
            {
                score = score.saturating_add(Q16 * 2);
                new_mask |= bit;
                break;
            }
        }
    }
    // Check multi-word synset phrase equivalence (`chief executive officer` <-> `ceo`, `"pass away"` <-> `died`)
    let rec_phrase = rec
        .pred_raw
        .iter()
        .filter(|w| *w != "of" && *w != "in")
        .cloned()
        .collect::<Vec<_>>()
        .join(" ");
    if rec_phrase.contains(' ') {
        if let Some((_, bits)) = q_phrase_links
            .iter()
            .find(|(qe, b)| qe == &rec_phrase && (*b & !new_mask) != 0)
        {
            score = score.saturating_add(Q16 * 3);
            new_mask |= *bits;
        }
    }
    for pr in &rec.pred_raw {
        let pr_root = deriv_root(pr);
        for (qe, qe_bits) in q_phrase_links {
            if (*qe_bits & !new_mask) != 0 && (qe == pr || deriv_root(qe) == pr_root) {
                score = score.saturating_add(Q16 * 2);
                new_mask |= *qe_bits;
                break;
            }
        }
    }

    let mut exp_bonus: u64 = 0;
    let max_exp_bonus: u64 = (Q16 * 3) >> 2;
    let mut matched_wn_hyper_any = false;
    for pr in &rec.pred_raw {
        for up in crate::wordnet::holonyms_and_upward(pr, 8) {
            let up_st = deriv_root(up);
            if let Some((idx, _)) = q_stems
                .iter()
                .take(64)
                .enumerate()
                .find(|&(idx, qs)| (new_mask & (1u64 << idx)) == 0 && qs == &up_st)
            {
                score = score.saturating_add(Q16);
                new_mask |= 1u64 << idx;
                matched_wn_hyper_any = true;
                break;
            }
        }
        if !matched_wn_hyper_any && (new_mask == used_mask) && exp_bonus < max_exp_bonus {
            if let Some((_, qe_bits)) = q_expanded
                .iter()
                .find(|(qe, b)| (*b & !new_mask) != 0 && qe == pr)
            {
                exp_bonus = max_exp_bonus;
                new_mask |= *qe_bits;
                break;
            }
            let pst = deriv_root(pr);
            let pst_trim = pst.trim_end_matches(|c| c == 'y' || c == 'i');
            if let Some((_, qe_bits)) = q_expanded.iter().find(|(qe, b)| {
                if (*b & !new_mask) == 0 {
                    return false;
                }
                let qst = deriv_root(qe);
                let qst_trim = qst.trim_end_matches(|c| c == 'y' || c == 'i');
                qst == pst
                    || (pst_trim.len() >= 4
                        && qst_trim.len() >= 4
                        && (pst_trim.starts_with(qst_trim) || qst_trim.starts_with(pst_trim)))
            }) {
                exp_bonus = exp_bonus.saturating_add(Q16 >> 1).min(max_exp_bonus);
                new_mask |= *qe_bits;
                continue;
            }
            for mid in crate::wordnet::expansion_lemmas(pr).into_iter().chain(
                crate::conceptnet::two_hop_neighbors(pr, 24)
                    .into_iter()
                    .map(|(s, _)| s),
            ) {
                if let Some((_, qe_bits)) = q_expanded
                    .iter()
                    .find(|(qe, b)| (*b & !new_mask) != 0 && qe == mid)
                {
                    exp_bonus = max_exp_bonus;
                    new_mask |= *qe_bits;
                    break;
                }
            }
        }
    }
    if new_mask == used_mask {
        return (0, used_mask);
    }
    (score.saturating_add(exp_bonus), new_mask)
}
