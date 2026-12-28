//! Stage 2: Index structures (`Vocab`, `Bag`, `TurnIx`, `Index`) and `build_index`.

use crate::retrieval::*;

pub(in crate::retrieval) mod epoch_seg_q16;
pub(in crate::retrieval) mod fluent_compiler;
pub(in crate::retrieval) mod kite_typed;
pub(in crate::retrieval) mod normalize;
pub(in crate::retrieval) mod policy;
pub(in crate::retrieval) mod postings;
pub(in crate::retrieval) mod rsb;

pub(in crate::retrieval) use self::normalize::*;
pub use self::policy::*;
pub(in crate::retrieval) use self::postings::*;
pub(in crate::retrieval) use self::rsb::*;

mod closed;
mod structs;
use closed::*;
pub(in crate::retrieval) use structs::*;

pub(in crate::retrieval) fn build_index(sessions: &[Session], p: &Params) -> Index {
    let nicks = SpeakerNickIndex::build(sessions);
    let mut vocab = Vocab::default();
    let mut turns: Vec<TurnIx> = Vec::new();
    let mut session_ids = Vec::new();
    let mut session_ts = Vec::new();
    let mut session_ep_keys = Vec::with_capacity(sessions.len());
    let mut session_turns = Vec::new();
    let mut session_entities = Vec::with_capacity(sessions.len());
    let mut session_content = Vec::with_capacity(sessions.len());
    let mut raw_standing_rules: Vec<RawStandingRule> = Vec::new();
    let mut turn_tech_handles: Vec<Vec<u32>> = Vec::new();
    let mut turn_prose_cache: Vec<String> = Vec::new();
    let mut cue_vocab: DetHashMap<String, u32> = DetHashMap::default();
    let mut turn_cues: Vec<Vec<u32>> = Vec::new();
    let mut role_cues: DetHashSet<u32> = DetHashSet::default();
    let mut constraint_terms: DetHashSet<u32> = DetHashSet::default();
    let mut standing_register: u64 = 0;
    let mut standing_directive_turns: Vec<usize> = Vec::new();
    let mut preference_directive_turns: Vec<usize> = Vec::new();
    let mut header_dict: DetHashMap<u64, Vec<HeaderKey>> = DetHashMap::default();
    let mut header_max_words = 0usize;
    for (si, s) in sessions.iter().enumerate() {
        let Some(first) = s.turns.first() else {
            continue;
        };
        let Some((full_h, core_h)) = extract_header_titles(&first.content) else {
            continue;
        };
        for (span_str, mult) in [(full_h, 1.0f32), (core_h, 0.88f32)] {
            let htoks = norm_span_tokens(span_str);
            if htoks.is_empty() || htoks.len() > 10 {
                continue;
            }
            if htoks.len() == 1 && (htoks[0].len() < 3 || stopwords().contains(htoks[0].as_str())) {
                continue;
            }
            header_max_words = header_max_words.max(htoks.len());
            let hids: Vec<u32> = htoks.iter().map(|w| vocab.intern(w)).collect();
            let hh = hash_u32_slice(&hids);
            let bucket = header_dict.entry(hh).or_default();
            if let Some(existing) = bucket.iter_mut().find(|k| k.tokens == hids) {
                if let Some(pair) = existing.sessions.iter_mut().find(|(id, _)| *id == si) {
                    pair.1 = pair.1.max(mult);
                } else {
                    existing.sessions.push((si, mult));
                }
            } else {
                bucket.push(HeaderKey {
                    tokens: hids,
                    sessions: vec![(si, mult)],
                });
            }
        }
    }

    // Pre-pass: collect exact single-token proper names evidenced by speakers, mid-clause capitalization, multi-word entity parts, or document header titles so sentence-initial occurrences of the same byte-equal name bind to the same identity node.
    let mut known_proper: DetHashSet<String> = DetHashSet::default();
    let mut cached_proper_ents: Vec<Vec<Vec<String>>> = Vec::with_capacity(sessions.len());
    for s in sessions {
        let mut s_proper = Vec::with_capacity(s.turns.len());
        for t in &s.turns {
            let sp = t.role.trim().to_lowercase();
            if !sp.is_empty() && sp != "user" && sp != "assistant" {
                for w in raw_tokens(&sp) {
                    if w.len() >= 3
                        && !STARTER_STOP.contains(&w.as_str())
                        && !stopwords().contains(w.as_str())
                    {
                        known_proper.insert(w);
                    }
                }
            }
            let ents = proper_entity_tokens(&t.content);
            for ent in &ents {
                if let Some(body) = ent.strip_prefix("\u{1}ent:") {
                    if !body.contains('_') && body.len() >= 3 {
                        known_proper.insert(body.to_string());
                    }
                }
            }
            s_proper.push(ents);
        }
        cached_proper_ents.push(s_proper);
    }

    for (si, s) in sessions.iter().enumerate() {
        let ts = if s.date.is_empty() {
            s.timestamp
        } else {
            match parse_date(&s.date) {
                0 => s.timestamp,
                t => t,
            }
        };
        session_ids.push(s.id.clone());
        session_ts.push(ts);
        let sess_scope = s.scope().unwrap_or("").to_string();
        session_ep_keys.push(session_episode_key_scoped(&s.id, &s.date, &sess_scope));
        let date_toks = if p.enable_deictic && ts != 0 {
            calendar_tokens(ts)
        } else {
            Vec::new()
        };
        let mut members = Vec::new();
        let mut s_ents = DetHashSet::default();
        let mut s_cont = DetHashSet::default();
        let mut speaker_names: DetHashSet<String> = DetHashSet::default();
        let mut named_roles_in_sess: Vec<String> = Vec::new();
        for t in &s.turns {
            let sp = t.role.trim().to_lowercase();
            if !sp.is_empty() && sp != "user" && sp != "assistant" {
                if !named_roles_in_sess.contains(&sp) {
                    named_roles_in_sess.push(sp.clone());
                }
                for w in raw_tokens(&sp) {
                    speaker_names.insert(w);
                }
            }
        }
        // Collect named speakers in this session keyed by speaker string (O(S^2) instead of O(T^2)) so vocative address ("Thanks, Caroline!") is capped at speaker identity parity (0.72).
        let mut other_speakers_by_role: DetHashMap<String, DetHashSet<String>> =
            DetHashMap::default();
        if !named_roles_in_sess.is_empty() {
            for spa in &named_roles_in_sess {
                let mut others = DetHashSet::default();
                for spb in &named_roles_in_sess {
                    if spb == spa {
                        continue;
                    }
                    for sw in raw_tokens(spb) {
                        if let Some(set) = nicks.witnessed.get(&sw) {
                            for nick in set {
                                others.insert(nick.clone());
                            }
                        }
                        others.insert(sw);
                    }
                }
                other_speakers_by_role.insert(spa.clone(), others);
            }
        }
        let mut all_named_speakers_set: DetHashSet<String> = DetHashSet::default();
        if !named_roles_in_sess.is_empty() {
            for spb in &named_roles_in_sess {
                for sw in raw_tokens(spb) {
                    if let Some(set) = nicks.witnessed.get(&sw) {
                        for nick in set {
                            all_named_speakers_set.insert(nick.clone());
                        }
                    }
                    all_named_speakers_set.insert(sw);
                }
            }
        }

        for (ti, t) in s.turns.iter().enumerate() {
            let turn_scope = t.scope().unwrap_or(sess_scope.as_str()).to_string();
            let (raw_prose_body, blip_opt) = split_blip_caption(&t.content);
            let (prose_body, tool_receipt_opt) = split_tool_call_receipt(raw_prose_body);
            let has_tool_call = tool_receipt_opt.is_some();
            let raw = raw_tokens(prose_body);
            let raw_set: DetHashSet<&str> = raw.iter().map(String::as_str).collect();
            let nick_bound = nicks.bindings_in(prose_body);
            let role = t.role.trim();
            let speaker = role.to_lowercase();
            let vocative_partners = if named_roles_in_sess.is_empty() {
                None
            } else {
                other_speakers_by_role
                    .get(&speaker)
                    .or(Some(&all_named_speakers_set))
            };
            let field = usize::from(p.enable_roles && role.eq_ignore_ascii_case("assistant"));
            let mut feats = Vec::new();
            let mut blip_feats = Vec::new();
            let mut seq = Vec::new();
            let mut content = DetHashSet::default();
            let mut entities = DetHashSet::default();
            let mut tech_handles: Vec<u32> = Vec::new();
            for w in raw.iter().filter(|w| is_content(w)) {
                let is_vocative_partner =
                    vocative_partners.is_some_and(|vp| vp.contains(w.as_str()));
                let e = vocab.intern(w);
                let tok_w = if is_vocative_partner { 0.72 } else { 1.0 };
                feats.push(Feat {
                    id: e,
                    w: tok_w,
                    counts_len: true,
                    inheritable: !is_vocative_partner,
                });
                content.insert(e);
                s_cont.insert(e);
                if let Some(full) = nick_bound.get(w.as_str()) {
                    if !raw_set.contains(full.as_str()) {
                        let voc = vocative_partners.is_some_and(|vp| {
                            vp.contains(full.as_str()) || vp.contains(w.as_str())
                        });
                        let fid = vocab.intern(full);
                        feats.push(Feat {
                            id: fid,
                            w: if voc { 0.72 } else { 1.0 },
                            counts_len: false,
                            inheritable: false,
                        });
                    }
                }
                let st = stem(w);
                let sid = if p.enable_stemming {
                    vocab.intern(&stem_term(&st))
                } else {
                    e
                };
                if p.enable_stemming && !is_vocative_partner {
                    feats.push(Feat {
                        id: sid,
                        w: 1.0,
                        counts_len: false,
                        inheritable: true,
                    });
                }
                seq.push((e, sid));
                if known_proper.contains(w) && !is_vocative_partner {
                    let eid = vocab.intern(&format!("\u{1}ent:{w}"));
                    entities.insert(eid);
                    s_ents.insert(eid);
                }
            }
            // Stream 2: Auxiliary BLIP caption field (w=0.75, b_blip=0, counts_len:false, inheritable:false) Index caption tokens into `blip_feats`, turn `content`, and `seq` (after sentinel gap) for turn-level visual queries without polluting session-level `s_cont`/`s_ents` exact masks.
            if let Some(cap) = blip_opt {
                if !seq.is_empty() {
                    seq.push((u32::MAX, u32::MAX));
                }
                for bw in raw_tokens(cap).into_iter().filter(|w| is_content(w)) {
                    let bid = vocab.intern(&bw);
                    blip_feats.push(Feat {
                        id: bid,
                        w: 1.0,
                        counts_len: false,
                        inheritable: false,
                    });
                    content.insert(bid);
                    let bsid = if p.enable_stemming {
                        let bst = stem(&bw);
                        let id = vocab.intern(&stem_term(&bst));
                        blip_feats.push(Feat {
                            id,
                            w: 0.75,
                            counts_len: false,
                            inheritable: false,
                        });
                        id
                    } else {
                        bid
                    };
                    seq.push((bid, bsid));
                }
                for bent in proper_entity_tokens(cap) {
                    let eid = vocab.intern(&bent);
                    blip_feats.push(Feat {
                        id: eid,
                        w: 0.85,
                        counts_len: false,
                        inheritable: false,
                    });
                    entities.insert(eid);
                }
            }
            // Stream 3: Structured `[tool_call ...]` receipt field (counts_len:false, inheritable:false).
            let mut tool_names: Vec<String> = Vec::new();
            let mut tool_has_mutation = false;
            let mut tool_has_rejected = false;
            let mut tool_bool_kv: Vec<(u32, bool)> = Vec::new();
            if let Some(receipt) = tool_receipt_opt {
                // Extract executed `[tool_call <fn>(` names and per-call commit/preview/rejected outcome.
                let mut rest = receipt;
                while let Some(pos) = rest.find("[tool_call ") {
                    let after = &rest[pos + "[tool_call ".len()..];
                    let next_call = after.find("[tool_call ").unwrap_or(after.len());
                    let call_seg = &after[..next_call];
                    let call_low = call_seg.to_ascii_lowercase();
                    let is_preview = call_low.contains("\"confirm\": false")
                        || call_low.contains("\"confirm\":false")
                        || call_low.contains("\"dry_run\": true")
                        || call_low.contains("\"dry_run\":true")
                        || call_low.contains("\"status\": \"preview\"")
                        || call_low.contains("\"status\":\"preview\"");
                    let is_rejected = call_low.contains("\"status\": \"rejected\"")
                        || call_low.contains("\"status\":\"rejected\"")
                        || call_low.contains("\"status\": \"error\"")
                        || call_low.contains("\"status\":\"error\"")
                        || call_low.contains("\"status\": \"failed\"")
                        || call_low.contains("\"status\":\"failed\"")
                        || call_low.contains("\"error\":");
                    if is_rejected {
                        tool_has_rejected = true;
                    }
                    let end = after
                        .find(|c: char| {
                            !c.is_ascii_alphanumeric() && c != '_' && c != '-' && c != '.'
                        })
                        .unwrap_or(after.len());
                    if end > 0 {
                        let fname = after[..end].to_ascii_lowercase();
                        let is_mut = has_closed_phrase_1(&fname);
                        if is_mut && !is_preview && !is_rejected {
                            tool_has_mutation = true;
                        }
                        if !tool_names.contains(&fname) {
                            tool_names.push(fname);
                        }
                    }
                    rest = &after[end..];
                }
                // Schema-agnostic JSON boolean KV extraction (`"key": true|false`) for polarity verification.
                {
                    let bytes = receipt.as_bytes();
                    let mut bi = 0usize;
                    while bi < bytes.len() {
                        if bytes[bi] == b'"' {
                            let kstart = bi + 1;
                            let mut kend = kstart;
                            while kend < bytes.len() && bytes[kend] != b'"' {
                                kend += 1;
                            }
                            if kend < bytes.len() && kend > kstart && kend - kstart <= 48 {
                                let mut vi = kend + 1;
                                while vi < bytes.len() && bytes[vi].is_ascii_whitespace() {
                                    vi += 1;
                                }
                                if vi < bytes.len() && bytes[vi] == b':' {
                                    vi += 1;
                                    while vi < bytes.len() && bytes[vi].is_ascii_whitespace() {
                                        vi += 1;
                                    }
                                    let bval = if receipt[vi..].starts_with("true") {
                                        Some(true)
                                    } else if receipt[vi..].starts_with("false") {
                                        Some(false)
                                    } else {
                                        None
                                    };
                                    if let Some(bv) = bval {
                                        let key_str = &receipt[kstart..kend];
                                        for part in
                                            key_str.split(|c: char| !c.is_ascii_alphanumeric())
                                        {
                                            let pl = part.to_ascii_lowercase();
                                            if pl.len() >= 3 && is_content(&pl) {
                                                let kid = vocab.intern(&stem_term(&stem(&pl)));
                                                if !tool_bool_kv.iter().any(|&(k, _)| k == kid) {
                                                    tool_bool_kv.push((kid, bv));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            bi = kend + 1;
                        } else {
                            bi += 1;
                        }
                    }
                }
                let mut seen_rcpt: DetHashSet<u32> = DetHashSet::default();
                for handle in extract_exact_technical_handles_scoped(receipt, &turn_scope) {
                    let hid = vocab.intern(&handle);
                    if seen_rcpt.insert(hid) {
                        feats.push(Feat {
                            id: hid,
                            w: 1.15,
                            counts_len: false,
                            inheritable: false,
                        });
                        entities.insert(hid);
                        content.insert(hid);
                        s_ents.insert(hid);
                        s_cont.insert(hid);
                    }
                }
                for (slot_tok, _) in typed_slot_tokens(receipt) {
                    let sid = vocab.intern(&slot_tok);
                    if seen_rcpt.insert(sid) {
                        feats.push(Feat {
                            id: sid,
                            w: 0.70,
                            counts_len: false,
                            inheritable: false,
                        });
                        entities.insert(sid);
                        s_ents.insert(sid);
                    }
                }
                for rent in proper_entity_tokens(receipt) {
                    let eid = vocab.intern(&rent);
                    if seen_rcpt.insert(eid) {
                        feats.push(Feat {
                            id: eid,
                            w: 0.85,
                            counts_len: false,
                            inheritable: false,
                        });
                        entities.insert(eid);
                        s_ents.insert(eid);
                    }
                }
                for rw in raw_tokens(receipt).into_iter().filter(|w| {
                    is_content(w)
                        && !matches!(
                            w.as_str(),
                            "tool_call" | "tool" | "call" | "true" | "false" | "null"
                        )
                }) {
                    let rid = vocab.intern(&rw);
                    if seen_rcpt.insert(rid) {
                        feats.push(Feat {
                            id: rid,
                            w: 0.65,
                            counts_len: false,
                            inheritable: false,
                        });
                        content.insert(rid);
                        s_cont.insert(rid);
                        if p.enable_stemming {
                            let rst = stem(&rw);
                            let rsid = vocab.intern(&stem_term(&rst));
                            if seen_rcpt.insert(rsid) {
                                feats.push(Feat {
                                    id: rsid,
                                    w: 0.45,
                                    counts_len: false,
                                    inheritable: false,
                                });
                            }
                        }
                    }
                }
            }
            // Pre-saturation BM25F title boost for structured `{Title}\n{Body}` documents.
            if let Some(core_title) = extract_header_title(prose_body) {
                for hw in raw_tokens(core_title).into_iter().filter(|w| is_content(w)) {
                    let hid = vocab.intern(&hw);
                    feats.push(Feat {
                        id: hid,
                        w: 1.5,
                        counts_len: true,
                        inheritable: false,
                    });
                    if p.enable_stemming {
                        let hst = stem(&hw);
                        let hsid = vocab.intern(&stem_term(&hst));
                        feats.push(Feat {
                            id: hsid,
                            w: 1.0,
                            counts_len: false,
                            inheritable: false,
                        });
                    }
                }
            }
            let turn_proper_ents = if blip_opt.is_none() && tool_receipt_opt.is_none() {
                std::mem::take(&mut cached_proper_ents[si][ti])
            } else {
                proper_entity_tokens(prose_body)
            };
            let speaker_toks_cache: Vec<String> = if vocative_partners.is_some() {
                raw_tokens(&speaker)
            } else {
                Vec::new()
            };
            for ent in turn_proper_ents {
                if let Some(body) = ent.strip_prefix("\u{1}ent:") {
                    if !body.contains('_')
                        && (vocative_partners.is_some_and(|vp| vp.contains(body))
                            || speaker_toks_cache.iter().any(|sw| sw == body))
                    {
                        continue;
                    }
                }
                let eid = vocab.intern(&ent);
                feats.push(Feat {
                    id: eid,
                    w: 1.0,
                    counts_len: false,
                    inheritable: true,
                });
                entities.insert(eid);
                s_ents.insert(eid);
            }
            for raw_word in prose_body.split_whitespace() {
                let word =
                    raw_word.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-');
                if word.is_empty() {
                    continue;
                }
                for (part, aux_w) in surface_aux_tokens(word) {
                    if raw_set.contains(part.as_str()) {
                        continue;
                    }
                    let id = vocab.intern(&part);
                    feats.push(Feat {
                        id,
                        w: aux_w,
                        counts_len: false,
                        inheritable: false,
                    });
                    if is_content(&part) {
                        content.insert(id);
                        s_cont.insert(id);
                    }
                }
            }
            let slots = typed_slot_tokens(prose_body);
            // Keep `is_personal_constraint` keyed strictly to recorded `key: value` slots so `plan_query` preserves the public `RankResult.intent.preference` contract; prose stance/choice turns enter `preference_directive_turns` and `role_objs` directly below.
            let is_personal_constraint = field == 0 && !slots.is_empty();
            if p.enable_deictic {
                for (d, w) in deictic_weighted_tokens(&raw, ts) {
                    feats.push(Feat {
                        id: vocab.intern(&d),
                        w,
                        counts_len: false,
                        inheritable: false,
                    });
                }
                for d in inline_date_tokens(prose_body) {
                    feats.push(Feat {
                        id: vocab.intern(&d),
                        w: 0.9,
                        counts_len: false,
                        inheritable: false,
                    });
                }
                for d in &date_toks {
                    feats.push(Feat {
                        id: vocab.intern(d),
                        w: p.date_weight,
                        counts_len: false,
                        inheritable: false,
                    });
                }
            }
            if !speaker.is_empty() && speaker != "user" && speaker != "assistant" {
                for w in raw_tokens(&speaker) {
                    let id = vocab.intern(&w);
                    // Speaker identity edge: own speech carries full parity (1.05) over vocative address.
                    feats.push(Feat {
                        id,
                        w: 1.05,
                        counts_len: false,
                        inheritable: false,
                    });
                    let eid = vocab.intern(&format!("\u{1}ent:{w}"));
                    entities.insert(eid);
                    s_ents.insert(eid);
                }
            }
            for (slot_key, slot_val) in slots {
                let slot_ent = vocab.intern(&format!("\u{1}slot:{slot_key}"));
                let kid = vocab.intern(&slot_key);
                let vid = vocab.intern(&slot_val);
                feats.push(Feat {
                    id: kid,
                    w: 0.5,
                    counts_len: false,
                    inheritable: false,
                });
                feats.push(Feat {
                    id: vid,
                    w: 1.6,
                    counts_len: false,
                    inheritable: true,
                });
                feats.push(Feat {
                    id: slot_ent,
                    w: 0.8,
                    counts_len: false,
                    inheritable: false,
                });
                content.insert(vid);
                s_cont.insert(vid);
                constraint_terms.insert(vid);
                entities.insert(slot_ent);
                s_ents.insert(slot_ent);
                tech_handles.push(slot_ent);
            }
            for h_str in extract_exact_technical_handles_scoped(prose_body, &turn_scope) {
                let hid = vocab.intern(&h_str);
                feats.push(Feat {
                    id: hid,
                    w: 1.25,
                    counts_len: false,
                    inheritable: true,
                });
                entities.insert(hid);
                s_ents.insert(hid);
                tech_handles.push(hid);
            }
            let (is_question, is_short_question) = detect_question(prose_body, raw.len());
            let qshape = analyze_question(
                &mut vocab,
                prose_body,
                is_question,
                p.enable_stemming,
                &speaker_names,
            );
            let is_pure_info_question = qshape.is_pure;
            let anaphoric = raw.iter().take(12).any(|w| ANAPHORS.contains(&w.as_str()));
            let raw_refs_idx: Vec<&str> = raw.iter().map(String::as_str).collect();
            let is_habitual =
                crate::retrieval::seating::standing_constraint_q16::is_habitual_first_person_utterance(
                    &raw_refs_idx,
                );
            // 4-bit ModalityMask (`0x01 = ASSERTED`, `0x02 = NEGATED`, `0x04 = HYPOTHETICAL`, `0x08 = INTERROGATIVE`).
            let modality_mask: u8 = {
                let mut mm: u8 = 0;
                if is_question {
                    mm |= 0x08;
                }
                let has_neg_m = raw.iter().any(|w| {
                    matches!(
                        w.as_str(),
                        "not"
                            | "never"
                            | "no"
                            | "none"
                            | "neither"
                            | "dont"
                            | "didnt"
                            | "wasnt"
                            | "werent"
                            | "cant"
                            | "cannot"
                            | "wont"
                            | "havent"
                            | "hasnt"
                            | "hadnt"
                    )
                });
                if has_neg_m {
                    mm |= 0x02;
                }
                let low_body_m = prose_body.to_ascii_lowercase();
                let has_past_realis = low_body_m.contains("yesterday")
                    || low_body_m.contains("last ")
                    || low_body_m.contains(" ago")
                    || raw.iter().any(|w| {
                        matches!(
                            w.as_str(),
                            "went" | "did" | "was" | "were" | "had" | "made" | "finished" | "saw"
                        )
                    });
                let is_pure_prospective = match_closed_chain_2(&low_body_m) && !has_past_realis;
                if is_pure_prospective {
                    mm |= 0x04;
                }
                if !is_question && !is_pure_prospective {
                    mm |= 0x01;
                }
                mm
            };
            // Relative-to-epoch timex compiler at ingest: compile relative dates ("last Saturday", "two Saturdays ago", "yesterday", "last year") against `ts` into canonical `[v_s, v_e)` spans and normalized calendar month/year features.
            let resolved_timex = if ts > 0 {
                crate::retrieval::graph::bitemporal_heideltime::compile_ingest_timex_anchors(
                    &raw_refs_idx,
                    ts,
                )
            } else {
                Vec::new()
            };
            if !resolved_timex.is_empty() {
                let (sess_y, _, _) =
                    crate::retrieval::graph::bitemporal_heideltime::epoch_ts_to_ymd_tokens(ts);
                let mut seen_timex_tok: DetHashSet<String> = DetHashSet::default();
                for &(iv_s, iv_e) in &resolved_timex {
                    let span = iv_e.saturating_sub(iv_s);
                    let mid = iv_s + span / 2;
                    if span <= 3 * 86_400 {
                        // Intern ONLY structured exact-day tokens (`__DATE__YYYY_MM_DD`, `__MD__MM_DD`) for resolved relative dates that shift to a DIFFERENT calendar day than the session date (`day != sess_day`, e.g., "yesterday", "last Friday").
                        let sess_day = ts.div_euclid(86_400);
                        let mut day_ts = if span > 86_400 { iv_s + 43_200 } else { mid };
                        loop {
                            if day_ts.div_euclid(86_400) != sess_day {
                                for ctok in calendar_tokens(day_ts) {
                                    if (ctok.starts_with("__DATE__") || ctok.starts_with("__MD__"))
                                        && seen_timex_tok.insert(ctok.clone())
                                    {
                                        let cid = vocab.intern(&ctok);
                                        feats.push(Feat {
                                            id: cid,
                                            w: 0.95,
                                            counts_len: false,
                                            inheritable: true,
                                        });
                                    }
                                }
                            }
                            day_ts = day_ts.saturating_add(86_400);
                            if span <= 86_400 || day_ts >= iv_e {
                                break;
                            }
                        }
                    }
                    let (ry, rm, _) =
                        crate::retrieval::graph::bitemporal_heideltime::epoch_ts_to_ymd_tokens(mid);
                    let y_str = ry.to_string();
                    if (ry != sess_y || span <= 45 * 86_400) && seen_timex_tok.insert(y_str.clone())
                    {
                        let yid = vocab.intern(&y_str);
                        feats.push(Feat {
                            id: yid,
                            w: 0.72,
                            counts_len: false,
                            inheritable: false,
                        });
                    }
                    if span <= 45 * 86_400 && seen_timex_tok.insert(rm.to_string()) {
                        let mid_id = vocab.intern(rm);
                        feats.push(Feat {
                            id: mid_id,
                            w: 0.72,
                            counts_len: false,
                            inheritable: false,
                        });
                    }
                }
            }
            // Strict speaker-attributed predicates (named speakers): identify content terms appearing ONLY in 2nd-person ("you"/"your") clauses without 1st-person ownership.
            let mut other_speaker_terms: DetHashSet<u32> = DetHashSet::default();
            if !speaker.is_empty() && speaker != "user" && speaker != "assistant" {
                let mut own_1sg_terms: DetHashSet<u32> = DetHashSet::default();
                for clause in prose_body.split(['.', '!', '?', ';']) {
                    let c_toks = raw_tokens(clause);
                    if c_toks.is_empty() {
                        continue;
                    }
                    let has_1sg_c = c_toks.iter().any(|w| {
                        matches!(
                            w.as_str(),
                            "i" | "my" | "me" | "myself" | "im" | "ive" | "id" | "we" | "our"
                        )
                    });
                    let has_2sg_c = c_toks.iter().any(|w| {
                        matches!(
                            w.as_str(),
                            "you"
                                | "your"
                                | "yours"
                                | "yourself"
                                | "youre"
                                | "youve"
                                | "youd"
                                | "youll"
                        )
                    });
                    if has_2sg_c && !has_1sg_c {
                        for w in &c_toks {
                            if is_content(w)
                                && let Some(cid) = vocab.get(w)
                            {
                                other_speaker_terms.insert(cid);
                            }
                        }
                    } else if has_1sg_c {
                        for w in &c_toks {
                            if is_content(w)
                                && let Some(cid) = vocab.get(w)
                            {
                                own_1sg_terms.insert(cid);
                            }
                        }
                    }
                }
                for owned in own_1sg_terms {
                    other_speaker_terms.remove(&owned);
                }
            }
            let has_temporal = !resolved_timex.is_empty()
                || raw.iter().any(|w| {
                    token_is_temporal_word(w.as_str())
                        || matches!(w.as_str(), "am" | "pm")
                        || (w.len() >= 3
                            && (w.ends_with("st")
                                || w.ends_with("nd")
                                || w.ends_with("rd")
                                || w.ends_with("th"))
                            && w[..w.len() - 2].chars().all(|c| c.is_ascii_digit()))
                });
            let has_numeric = prose_body.chars().any(|c| c.is_ascii_digit());
            let has_spatial = !entities.is_empty() && raw.iter().any(|w| closed_locative(w));
            let has_causal = !t.links.is_empty();
            let is_standing_policy = field == 0 && utterance_is_standing_policy(prose_body);
            // A short turn with no date, digit, or proper name is a backchannel by shape — EXCEPT concise 1st-person declarative identity/diagnosis/status statements ("I've been diagnosed with asthma.", "I'm pregnant now.", "I am a veteran.").
            let is_1p_state_decl = field == 0 && !is_question && !content.is_empty() && {
                let pl = prose_body.trim_start().to_ascii_lowercase();
                let opens_1p_state = match_closed_chain_3(&pl);
                let is_courtesy_short = match_closed_chain_4(&pl);
                opens_1p_state && !is_courtesy_short && !prose_body.contains('?')
            };
            let is_backchannel = !is_question
                && content.len() <= 2
                && !has_temporal
                && !has_numeric
                && entities.is_empty()
                && !is_standing_policy
                && !is_1p_state_decl;
            let mut role_objs: Vec<u32> = Vec::new();
            if field == 0 && !is_backchannel {
                let (r_objs, _r_attrs) = step14_extract_role_frames(prose_body);
                for obj in r_objs {
                    let pid = vocab.intern(&obj);
                    if !role_objs.contains(&pid) {
                        role_objs.push(pid);
                    }
                    if p.enable_stemming {
                        let st = stem(&obj);
                        let sid = vocab.intern(&stem_term(&st));
                        if !role_objs.contains(&sid) {
                            role_objs.push(sid);
                        }
                    }
                }
            }
            // Closed-class 1st-person prose personal state/disclosure detector (zero topic words):
            let has_prose_disclosure = field == 0
                && !is_pure_info_question
                && !is_backchannel
                && !is_standing_policy
                && (is_personal_constraint
                    || is_habitual
                    || (raw_refs_idx.iter().take(8).any(|&w| {
                        matches!(
                            w,
                            "i" | "im"
                                | "i'm"
                                | "ive"
                                | "i've"
                                | "id"
                                | "i'd"
                                | "my"
                                | "our"
                                | "we"
                                | "we're"
                                | "we've"
                        )
                    }) && raw_refs_idx.iter().any(|&w| in_closed_set_1(w))
                        && content.len() >= 2));
            let is_initiative = field == 0
                && !is_standing_policy
                && !anaphoric
                && !is_short_question
                && content.len() >= 4;
            let turn_idx = turns.len();
            if field == 0
                && !is_standing_policy
                && !is_short_question
                && ((!is_pure_info_question && is_personal_constraint)
                    || has_compound_preference_frame(prose_body)
                    || has_comparative_choice_frame(prose_body))
            {
                preference_directive_turns.push(turn_idx);
            }
            if field == 0
                && (is_standing_policy
                    || is_personal_constraint
                    || is_durable_user_directive(prose_body))
            {
                for &cid in &content {
                    standing_register |= 1u64 << (cid % 64);
                }
                standing_directive_turns.push(turn_idx);
            }
            if is_standing_policy {
                let (has_explicit_scope, scope_words) = extract_rule_scope(prose_body);
                raw_standing_rules.push((
                    standing_policy_id(prose_body),
                    turn_idx,
                    si,
                    ts,
                    has_explicit_scope,
                    scope_words,
                    extract_rule_condition(prose_body),
                ));
            }
            let id = if t.id.is_empty() {
                format!("{}#{}", s.id, ti)
            } else {
                t.id.clone()
            };
            let body_for_headers = if extract_header_titles(prose_body).is_some() {
                prose_body
                    .split_once('\n')
                    .map(|(_, rest)| rest)
                    .unwrap_or(prose_body)
            } else {
                prose_body
            }
            .to_string();
            turn_tech_handles.push(tech_handles);
            turn_prose_cache.push(prose_body.to_string());
            turn_cues.push(intern_cues(&t.content, &mut cue_vocab));
            role_cues.extend(intern_cues(&t.role, &mut cue_vocab));
            members.push(turn_idx);
            turns.push(TurnIx {
                session: si,
                id,
                scope: turn_scope,
                field,
                feats,
                blip_feats,
                seq,
                content,
                entities,
                body_for_headers,
                span_ids_cache: OnceLock::new(),
                speaker,
                is_question,
                is_pure_info_question,
                pre_question_ids: qshape.pre_ids,
                question_clause_ids: qshape.clause_ids,
                answers_question: false,
                is_short_reply: false,
                is_bare_spp: false,
                is_habitual,
                other_speaker_terms,
                resolved_timex,
                modality_mask,
                is_backchannel,
                anaphoric,
                is_personal_constraint,
                has_prose_disclosure,
                has_pref_clause: field == 0
                    && crate::retrieval::query::pref_clauses::extract_pref_clause_profile(
                        prose_body,
                        is_personal_constraint,
                        is_standing_policy,
                    )
                    .has_pref_clause,
                is_meta_format_rule: field == 0
                    && crate::retrieval::query::pref_clauses::extract_pref_clause_profile(
                        prose_body,
                        is_personal_constraint,
                        is_standing_policy,
                    )
                    .is_meta_format_rule,
                fluent_atoms: fluent_compiler::extract_turn_fluents(
                    turn_idx,
                    prose_body,
                    is_standing_policy,
                    &vocab,
                ),
                has_temporal,
                has_numeric,
                has_spatial,
                has_causal,
                is_short_question,
                is_standing_policy,
                is_initiative,
                answers: None,
                exact_edges: Vec::new(),
                policy_backlinks: Vec::new(),
                supersedes_turns: Vec::new(),
                stability: t.stability,
                form_clock: has_iso_or_hhmm(prose_body),
                form_digit: has_ascii_digit(prose_body),
                form_handle: has_handle_or_path(prose_body),
                form_midcap: has_mid_sentence_name(prose_body),
                slot_entities: count_slot_entities_mode(prose_body, false),
                slot_entities_clean: count_slot_entities_mode(prose_body, true),
                list_item_count: step9_list_item_count(prose_body),
                first_move_num: step9_first_move_num(prose_body),
                role_objs,
                raw_links: t.links.clone(),
                outcome_edges: Vec::new(),
                has_tool_call,
                tool_has_mutation,
                tool_has_rejected,
                tool_bool_kv,
                tool_names,
                coref_entities: Vec::new(),
                body: if replay_dump_path().is_some() {
                    prose_body.to_string()
                } else {
                    String::new()
                },
            });
        }
        session_turns.push(members);
        session_entities.push(s_ents);
        session_content.push(s_cont);
    }
    // Mark DAMSL adjacency pairs before bag construction: question/answer pairs AND short value/commitment replies to preceding statements ("Done.", "Last Tuesday.", "Me too!").
    for members in &session_turns {
        for pos in 1..members.len() {
            let (a, b) = (members[pos - 1], members[pos]);
            if turns[a].speaker != turns[b].speaker {
                turns[b].answers = Some(a);
                if turns[a].is_question {
                    turns[b].answers_question = true;
                }
                if !turns[b].is_question
                    && !turns[b].is_backchannel
                    && turns[b].content.len() <= 5
                    && (turns[a].is_question
                        || turns[b].anaphoric
                        || turns[b].content.len() <= 2
                        || turns[b].has_temporal
                        || turns[b].has_numeric)
                {
                    turns[b].is_short_reply = true;
                }
                if turns[b].answers_question
                    && !turns[b].is_question
                    && !turns[b].is_backchannel
                    && turns[b].content.len() <= 3
                {
                    turns[b].is_bare_spp = true;
                }
            }
        }
    }

    let mut id_at: DetHashMap<String, usize> = DetHashMap::default();
    for (i, t) in turns.iter().enumerate() {
        if !t.id.is_empty() {
            id_at.entry(t.id.clone()).or_insert(i);
        }
    }
    for ti in 0..turns.len() {
        let pending = std::mem::take(&mut turns[ti].raw_links);
        let from_id = turns[ti].id.clone();
        for link in pending {
            if link.kind == "scope" {
                continue;
            }
            let Some(&target) = id_at.get(&link.to) else {
                continue;
            };
            if target == ti {
                continue;
            }
            // Self-Plasticizing Strata Conductance (#854): parse exact recorded outcome links (`"outcome:<type>"`, `"outcome:<type>:<receipt_id>"`, or bare exact outcome type) symmetrically onto both endpoints without altering static `exact_edges` topology.
            let parsed_outcome: Option<(String, String)> =
                if let Some(rest) = link.kind.strip_prefix("outcome:") {
                    let (otype, rcpt) = match rest.split_once(':') {
                        Some((o, r)) if !r.is_empty() => (o, r.to_string()),
                        Some((o, _)) => (o, format!("outcome:{o}:{from_id}->{}", link.to)),
                        None => (rest, format!("outcome:{rest}:{from_id}->{}", link.to)),
                    };
                    if crate::composition::outcome_conductance_delta_q16(otype) != 0 {
                        Some((otype.to_string(), rcpt))
                    } else {
                        None
                    }
                } else if crate::composition::outcome_conductance_delta_q16(&link.kind) != 0 {
                    Some((
                        link.kind.clone(),
                        format!("outcome:{}:{from_id}->{}", link.kind, link.to),
                    ))
                } else {
                    None
                };
            if let Some((otype, rcpt)) = parsed_outcome {
                turns[ti]
                    .outcome_edges
                    .push((target, otype.clone(), rcpt.clone()));
                turns[target].outcome_edges.push((ti, otype, rcpt));
            } else {
                turns[ti].exact_edges.push((link.degree.max(2), target));
            }
        }
    }
    for tr in &mut turns {
        if !tr.outcome_edges.is_empty() {
            tr.outcome_edges.sort();
            tr.outcome_edges.dedup();
        }
    }

    let (session_rsb_back, session_supersedes_back, session_episode_prev) =
        rsb::build_rsb_and_supersession_edges(
            &session_turns,
            &session_ep_keys,
            &session_ts,
            &turn_tech_handles,
            &constraint_terms,
            &turn_prose_cache,
            &mut turns,
        );

    // Session bags (own text + field-2 BLIP), uncarried turn bags (`turn_own_bags`), and carried turn bags (`turn_bags` — never carrying into questions!).
    let mut session_bags = Vec::with_capacity(session_turns.len());
    let mut turn_own_bags: Vec<Bag> = (0..turns.len()).map(|_| Bag::default()).collect();
    let mut turn_bags: Vec<Bag> = (0..turns.len()).map(|_| Bag::default()).collect();
    for members in &session_turns {
        let mut sb = Bag::default();
        for (pos, &ti) in members.iter().enumerate() {
            let t = &turns[ti];
            for &f in &t.feats {
                sb.add(t.field, f, 1.0);
                turn_own_bags[ti].add(t.field, f, 1.0);
                turn_bags[ti].add(t.field, f, 1.0);
            }
            for &bf in &t.blip_feats {
                sb.add(2, bf, 1.0);
                turn_own_bags[ti].add(2, bf, 1.0);
                turn_bags[ti].add(2, bf, 1.0);
            }
            // Bare-SPP Ellipsis Fusion: fuse 1-3 word sub-sentential replies ("Barely!", "Last Tuesday.") with their parent question's inheritable open-class predicates directly into `turn_own_bags[ti]` at index time so `t_own` & `t_exact_mask` carry the question's predicate terms onto the gold answer turn.
            if p.enable_carry && pos > 0 && t.is_bare_spp {
                let src = &turns[members[pos - 1]];
                let field = t.field;
                let spp_feats: Vec<Feat> = src
                    .feats
                    .iter()
                    .copied()
                    .filter(|f| f.inheritable)
                    .collect();
                for f in spp_feats {
                    turn_own_bags[ti].add_inherited(field, f, 0.65);
                }
            }
            // In named-speaker dialogues (`LoCoMo`), a follow-up question does NOT state the previous speaker's facts; in `user`/`assistant` dialogues, user follow-up questions still inherit conversational context (`pos - k`).
            let is_named_speaker_q = t.is_question
                && !t.speaker.is_empty()
                && t.speaker != "user"
                && t.speaker != "assistant";
            if p.enable_carry && pos > 0 && !is_named_speaker_q {
                let answer = t.answers_question;
                let factor = if t.is_backchannel {
                    0.15
                } else if answer || t.anaphoric {
                    0.85
                } else {
                    p.carry_plain_factor
                };
                let field = t.field;
                let mut inherited: Vec<(Feat, f32)> = Vec::new();
                for k in 1..=3usize {
                    if pos < k {
                        break;
                    }
                    let src = &turns[members[pos - k]];
                    let w = if k == 1 && answer {
                        p.carry_answer
                    } else if k == 1 && t.is_short_reply {
                        0.75
                    } else {
                        p.carry[k - 1] * factor
                    };
                    if w <= 0.0 {
                        continue;
                    }
                    // Inherit open-class content (exact + stem + hypernym + proper entities), never speaker tag or dates.
                    for &f in src.feats.iter().filter(|f| f.inheritable) {
                        inherited.push((f, w));
                    }
                }
                for (f, w) in inherited {
                    turn_bags[ti].add_inherited(field, f, w);
                }
            }
            // Third-position uptake: a concise value-bearing turn inherits light context from pos + 1.
            if p.enable_carry
                && !t.is_backchannel
                && !t.is_question
                && t.content.len() <= 4
                && pos + 1 < members.len()
            {
                let nxt = &turns[members[pos + 1]];
                for &f in nxt.feats.iter().filter(|f| f.inheritable) {
                    turn_bags[ti].add_inherited(t.field, f, 0.25);
                }
            }
        }
        session_bags.push(sb);
    }

    // Max-passage windows.
    let w = p.window.max(1);
    let mut windows = Vec::new();
    let mut window_bags = Vec::new();
    for (si, members) in session_turns.iter().enumerate() {
        if members.is_empty() {
            continue;
        }
        let last_start = members.len().saturating_sub(w);
        for start in 0..=last_start {
            let end = (start + w).min(members.len()) - 1;
            let mut b = Bag::default();
            for &ti in &members[start..=end] {
                for &f in &turns[ti].feats {
                    b.add(turns[ti].field, f, 1.0);
                }
                for &bf in &turns[ti].blip_feats {
                    b.add(2, bf, 1.0);
                }
            }
            windows.push((si, start, end));
            window_bags.push(b);
        }
    }

    let s_stats = stats_of(&session_bags);
    let t_own_stats = stats_of(&turn_own_bags);
    let t_stats = stats_of(&turn_bags);
    let w_stats = stats_of(&window_bags);

    // Precompute rarest non-hub tokens per session (`df >= 2 && df <= 0.20 * N`, up to 32 sorted) for GhostLink Ochiai divergence (`1 - |Nt(a) & Nt(b)| / sqrt(|Nt(a)| * |Nt(b)|)`).
    let ns_total = session_bags.len();
    let max_rare_nt_df = ((s_stats.n * 0.20).max(4.0)) as u32;
    let session_rare_nt: Vec<Vec<u32>> = session_content
        .iter()
        .map(|sc| {
            let mut v: Vec<(u32, u32)> = sc
                .iter()
                .filter_map(|&id| {
                    let df = s_stats.df.get(&id).copied().unwrap_or(0);
                    (df >= 2 && df <= max_rare_nt_df).then_some((df, id))
                })
                .collect();
            v.sort_unstable();
            let mut ids: Vec<u32> = v.into_iter().take(32).map(|(_, id)| id).collect();
            ids.sort_unstable();
            ids
        })
        .collect();

    let fan_cut = if ns_total >= 16 {
        ((s_stats.n * 0.12).max(4.0)) as u32
    } else {
        u32::MAX
    };
    let mut standing_rules = Vec::with_capacity(raw_standing_rules.len());
    for (policy_key, turn_idx, sess_idx, ts, has_explicit_scope, scope_words, condition_words) in
        raw_standing_rules
    {
        let mut condition = DetHashSet::default();
        for w in &condition_words {
            if let Some(id) = vocab.get(w.as_str()) {
                condition.insert(id);
            }
            if let Some(sid) = vocab.get(&stem_term(&stem(w))) {
                condition.insert(sid);
            }
        }
        let mut scope = DetHashSet::default();
        for w in &scope_words {
            if let Some(id) = vocab.get(w.as_str()) {
                let df = t_own_stats.df.get(&id).copied().unwrap_or(0);
                if corpus_frame(t_own_stats.n as usize, df) {
                    continue;
                }
            }
            if let Some(id) = vocab.get(w) {
                if s_stats.df.get(&id).copied().unwrap_or(0) <= fan_cut {
                    scope.insert(id);
                }
            }
            let st = stem(w);
            if let Some(sid) = vocab.get(&stem_term(&st)) {
                if s_stats.df.get(&sid).copied().unwrap_or(0) <= fan_cut {
                    scope.insert(sid);
                }
            }
        }
        let mut assistant_nouns = DetHashSet::default();
        let members = &session_turns[sess_idx];
        if let Some(pos) = members.iter().position(|&ti| ti == turn_idx) {
            // `asbab_occasio_index`: enrich standing-rule scope with rare eliciting tokens (`df <= 8`) from adjacent same-session context (`pos - 2 ..= pos + 1`) so zero-overlap directives retrieve.
            let ctx_lo = pos.saturating_sub(2);
            let ctx_hi = (pos + 1).min(members.len().saturating_sub(1));
            for &ctx_ti in &members[ctx_lo..=ctx_hi] {
                if ctx_ti == turn_idx || turns[ctx_ti].is_standing_policy {
                    continue;
                }
                for &cid in &turns[ctx_ti].content {
                    let t_df = t_own_stats.df.get(&cid).copied().unwrap_or(99);
                    let s_df = s_stats.df.get(&cid).copied().unwrap_or(99);
                    if t_df <= 8 && s_df <= fan_cut {
                        scope.insert(cid);
                        if let Some(w_str) = vocab.names.get(cid as usize)
                            && !w_str.starts_with('\u{1}')
                        {
                            let st = stem(w_str);
                            if let Some(sid) = vocab.get(&stem_term(&st))
                                && s_stats.df.get(&sid).copied().unwrap_or(99) <= fan_cut
                            {
                                scope.insert(sid);
                            }
                        }
                    }
                }
            }
            if pos + 1 < members.len() {
                let adj = &turns[members[pos + 1]];
                if adj.field == 1 {
                    for &cid in &adj.content {
                        if s_stats.df.get(&cid).copied().unwrap_or(0) <= fan_cut {
                            assistant_nouns.insert(cid);
                        }
                    }
                }
            }
        }
        standing_rules.push(StandingRule {
            policy_key,
            turn: turn_idx,
            session: sess_idx,
            ts,
            has_explicit_scope,
            scope,
            assistant_nouns,
            condition,
            condition_words,
        });
    }

    let vocab_len = vocab.names.len();
    let s_postings = build_postings(&session_bags, vocab_len);
    let w_postings = build_postings(&window_bags, vocab_len);
    let t_postings = build_turn_postings(&turn_bags, &turn_own_bags, vocab_len);

    let is_monologue_stream = !turns.iter().any(|t| t.field == 1)
        && !turns
            .iter()
            .take(16)
            .any(|t| !t.speaker.is_empty() && t.speaker != "user" && t.speaker != "assistant");
    let (torrens_records, torrens_superseded, spatial_events) =
        crate::retrieval::graph::torrens::build_torrens_and_spatial_index(
            &turn_prose_cache,
            &turns,
        );

    let mut turn_superseded = if is_monologue_stream {
        torrens_superseded.clone()
    } else {
        vec![false; turns.len()]
    };
    for t in &turns {
        for &old in &t.supersedes_turns {
            if old < turn_superseded.len() {
                turn_superseded[old] = true;
            }
        }
    }

    let (bridge_vocab, turn_bridge_postings, ppmi_neighbors) =
        postings::build_bridge_postings_and_ppmi(p, &vocab, &turns, &t_own_stats);

    // Speaker-Scoped Standing Trait Bag (named-speaker dialogues): Gather high-IC predicates from each speaker's first-person declarative turns (`I`/`my`/`me`), weighting habitual aspect turns 2x and skipping 2nd-person `other_speaker_terms`.
    let mut speaker_trait_bags: std::collections::BTreeMap<String, Vec<(u32, u64)>> =
        std::collections::BTreeMap::new();
    {
        let ns_u32 = (session_turns.len() as u32).max(1);
        let trait_df_cap = (ns_u32 * 2 / 3).clamp(3, 28);
        let mut raw_traits: std::collections::BTreeMap<
            String,
            std::collections::BTreeMap<u32, u64>,
        > = std::collections::BTreeMap::new();
        for (ti, tr) in turns.iter().enumerate() {
            if tr.is_question
                || tr.is_backchannel
                || turn_superseded.get(ti).copied().unwrap_or(false)
                || tr.speaker.is_empty()
                || tr.speaker == "user"
                || tr.speaker == "assistant"
            {
                continue;
            }
            let sp_key = tr.speaker.to_ascii_lowercase();
            let toks = raw_tokens(&turn_prose_cache[ti]);
            let has_1sg = toks.iter().any(|w| {
                matches!(
                    w.as_str(),
                    "i" | "my" | "me" | "myself" | "im" | "ive" | "id" | "we" | "our"
                )
            });
            if !has_1sg && !tr.is_habitual {
                continue;
            }
            let mult: u64 = if tr.is_habitual { 2 } else { 1 };
            let entry = raw_traits.entry(sp_key).or_default();
            for &cid in &tr.content {
                if tr.other_speaker_terms.contains(&cid) {
                    continue;
                }
                let df = s_stats.df.get(&cid).copied().unwrap_or(0);
                if (1..=trait_df_cap).contains(&df) {
                    let ic =
                        crate::retrieval::fusion::aspect_coverage_q16::aspect_ic_q16(df, ns_u32);
                    *entry.entry(cid).or_insert(0) += ic.saturating_mul(mult);
                }
            }
        }
        for (sp, map) in raw_traits {
            let mut vec: Vec<(u32, u64)> = map.into_iter().collect();
            vec.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            vec.truncate(64);
            speaker_trait_bags.insert(sp, vec);
        }
    }

    // Ingest-time sliding-window within-session anaphoric coreference: bind up to 4 rarest topic entity IDs (`df <= 12`) from the preceding 1..=2 turns in the same session onto anaphoric or definite-NP follow-up turns without modifying BM25F `dl`.
    let coref_max_df = ((turns.len() / 30).clamp(8, 16)) as u32;
    for members in &session_turns {
        for pos in 1..members.len() {
            let ti = members[pos];
            let needs_coref = turns[ti].anaphoric
                || turns[ti]
                    .body_for_headers
                    .to_ascii_lowercase()
                    .contains(" the ");
            if !needs_coref {
                continue;
            }
            let mut cands: Vec<(u32, u32)> = Vec::new();
            let start = pos.saturating_sub(2);
            for &prev_ti in &members[start..pos] {
                for &eid in &turns[prev_ti].entities {
                    if turns[ti].entities.contains(&eid) {
                        continue;
                    }
                    let df = t_own_stats.df.get(&eid).copied().unwrap_or(1);
                    if (1..=coref_max_df).contains(&df) && !cands.iter().any(|&(id, _)| id == eid) {
                        cands.push((eid, df));
                    }
                }
            }
            if !cands.is_empty() {
                cands.sort_by_key(|&(id, df)| (df, id));
                cands.truncate(4);
                turns[ti].coref_entities = cands.into_iter().map(|(id, _)| id).collect();
            }
        }
    }

    // Compile LCseg-PELT epochs + TDT novelty flux (zero-vector, timestamp-free longitudinal spine).
    let epoch_seg = epoch_seg_q16::compute_unsupervised_epochs(
        &session_turns,
        &turns,
        &session_content,
        &s_stats.df,
    );
    let session_epoch = epoch_seg.session_epoch;
    let epoch_bounds = epoch_seg.epoch_bounds;
    let session_novelty_q16 = epoch_seg.session_novelty_q16;
    // Compile Event Calculus Fluent Ledger (`ECFL`) mutual-exclusion transitions.
    let fluent_transitions = fluent_compiler::compile_fluent_transitions(&turns, &t_own_stats.df);
    for ft in &fluent_transitions {
        if ft.explicit_replace
            && ft.from < turns.len()
            && ft.terminates < turns.len()
            && !turns[ft.from].supersedes_turns.contains(&ft.terminates)
        {
            turns[ft.from].supersedes_turns.push(ft.terminates);
            if ft.terminates < turn_superseded.len() {
                turn_superseded[ft.terminates] = true;
            }
        }
    }

    let has_tool_calls = turns.iter().any(|t| t.has_tool_call);

    Index {
        vocab,
        session_ids,
        session_ts,
        session_turns,
        session_entities,
        session_content,
        session_rare_nt,
        session_rsb_back,
        session_supersedes_back,
        session_episode_prev,
        turns,
        session_bags,
        turn_own_bags,
        turn_bags,
        windows,
        window_bags,
        s_stats,
        t_own_stats,
        t_stats,
        w_stats,
        constraint_terms,
        standing_rules,
        header_dict,
        header_max_words,
        nicks,
        turn_cues,
        cue_vocab,
        role_cues,
        s_postings,
        w_postings,
        t_postings,
        bridge_vocab,
        turn_bridge_postings,
        ppmi_neighbors,
        turn_superseded,
        standing_register,
        standing_directive_turns,
        preference_directive_turns,
        torrens_records,
        torrens_superseded,
        spatial_events,
        fellegi_aliases: OnceLock::new(),
        speaker_trait_bags,
        has_tool_calls,
        kite: OnceLock::new(),
        session_epoch,
        epoch_bounds,
        session_novelty_q16,
        fluent_transitions,
    }
}
