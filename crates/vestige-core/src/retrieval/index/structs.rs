use super::*;

// INDEX

#[derive(Default)]
pub(in crate::retrieval) struct Vocab {
    pub(in crate::retrieval) map: DetHashMap<String, u32>,
    pub(in crate::retrieval) names: Vec<String>,
}

impl Vocab {
    pub(in crate::retrieval) fn intern(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.map.get(s) {
            return id;
        }
        let id = self.names.len() as u32;
        self.map.insert(s.to_string(), id);
        self.names.push(s.to_string());
        id
    }
    pub(in crate::retrieval) fn get(&self, s: &str) -> Option<u32> {
        self.map.get(s).copied()
    }
}

#[derive(Clone, Copy)]
pub(in crate::retrieval) struct Feat {
    pub(in crate::retrieval) id: u32,
    pub(in crate::retrieval) w: f32,
    pub(in crate::retrieval) counts_len: bool,
    pub(in crate::retrieval) inheritable: bool,
}

#[derive(Default, Clone)]
pub(in crate::retrieval) struct Bag {
    pub(in crate::retrieval) tf: [DetHashMap<u32, f32>; 3],
    pub(in crate::retrieval) len: [f32; 3],
}

impl Bag {
    pub(in crate::retrieval) fn add(&mut self, field: usize, f: Feat, scale: f32) {
        *self.tf[field].entry(f.id).or_insert(0.0) += f.w * scale;
        if f.counts_len {
            self.len[field] += f.w * scale;
        }
    }

    pub(in crate::retrieval) fn add_inherited(&mut self, field: usize, f: Feat, scale: f32) {
        *self.tf[field].entry(f.id).or_insert(0.0) += f.w * scale;
        if f.counts_len {
            self.len[field] += 0.50 * f.w * scale;
        }
    }

    #[inline]
    pub(in crate::retrieval) fn total_len_q16(&self) -> u64 {
        let sum = self.len[0] + self.len[1] + self.len[2];
        if sum <= 0.0 || !sum.is_finite() {
            0
        } else {
            (sum * 65_536.0) as u64
        }
    }

    #[inline]
    pub(in crate::retrieval) fn tf_capped64_q16(&self, id: u32) -> u64 {
        let sum = self.tf[0].get(&id).copied().unwrap_or(0.0)
            + self.tf[1].get(&id).copied().unwrap_or(0.0)
            + self.tf[2].get(&id).copied().unwrap_or(0.0);
        if sum <= 0.0 || !sum.is_finite() {
            0
        } else {
            (sum.min(64.0) * 65_536.0) as u64
        }
    }
}

pub(in crate::retrieval) struct StandingRule {
    pub(in crate::retrieval) policy_key: String,
    pub(in crate::retrieval) turn: usize,
    pub(in crate::retrieval) session: usize,
    pub(in crate::retrieval) ts: i64,
    pub(in crate::retrieval) has_explicit_scope: bool,
    pub(in crate::retrieval) scope: DetHashSet<u32>,
    pub(in crate::retrieval) assistant_nouns: DetHashSet<u32>,
    /// Exact + stem ids of the rule's own condition clause (empty = unconditional).
    pub(in crate::retrieval) condition: DetHashSet<u32>,
    /// Surface words of the condition clause (for WordNet lemma matching).
    pub(in crate::retrieval) condition_words: Vec<String>,
}

pub(in crate::retrieval) struct TurnIx {
    pub(in crate::retrieval) session: usize,
    pub(in crate::retrieval) id: String,
    pub(in crate::retrieval) scope: String,
    pub(in crate::retrieval) field: usize,
    pub(in crate::retrieval) feats: Vec<Feat>,
    pub(in crate::retrieval) blip_feats: Vec<Feat>,
    /// Exact/stem term ids of content tokens in order, for span proximity.
    pub(in crate::retrieval) seq: Vec<(u32, u32)>,
    pub(in crate::retrieval) content: DetHashSet<u32>,
    /// Capitalized proper-entity term IDs inside this turn.
    pub(in crate::retrieval) entities: DetHashSet<u32>,
    /// Body text (header line removed) for lazy exact title-span linking on hot anchors.
    pub(in crate::retrieval) body_for_headers: String,
    pub(in crate::retrieval) span_ids_cache: OnceLock<Vec<u32>>,
    pub(in crate::retrieval) speaker: String,
    pub(in crate::retrieval) is_question: bool,
    pub(in crate::retrieval) is_pure_info_question: bool,
    pub(in crate::retrieval) pre_question_ids: DetHashSet<u32>,
    pub(in crate::retrieval) question_clause_ids: DetHashSet<u32>,
    pub(in crate::retrieval) answers_question: bool,
    pub(in crate::retrieval) is_short_reply: bool,
    /// Bare sub-sentential reply (`<= 3` content tokens) directly answering a prior speaker's question.
    pub(in crate::retrieval) is_bare_spp: bool,
    /// Closed-class first-person habitual aspect bit (separates standing habits from one-off events).
    pub(in crate::retrieval) is_habitual: bool,
    /// Content term IDs appearing only in 2nd-person ("you"/"your") clauses without 1SG ownership.
    pub(in crate::retrieval) other_speaker_terms: DetHashSet<u32>,
    /// Ingest-compiled relative-to-epoch temporal intervals `[v_s, v_e)` resolved against `session_ts`.
    pub(in crate::retrieval) resolved_timex: Vec<(i64, i64)>,
    /// 4-bit ModalityMask: `0x01 = ASSERTED`, `0x02 = NEGATED`, `0x04 = HYPOTHETICAL`, `0x08 = INTERROGATIVE`.
    pub(in crate::retrieval) modality_mask: u8,
    pub(in crate::retrieval) is_backchannel: bool,
    pub(in crate::retrieval) anaphoric: bool,
    pub(in crate::retrieval) is_personal_constraint: bool,
    /// Closed-class 1st-person prose personal state/disclosure flag (preserves `is_personal_constraint` contract).
    pub(in crate::retrieval) has_prose_disclosure: bool,
    /// Clause-level preference/constraint flag (`DIH-PCE`: detects preferences even in compound `?` turns).
    pub(in crate::retrieval) has_pref_clause: bool,
    /// Closed-class formatting/output standing policy flag (separates format directives from personal preferences).
    pub(in crate::retrieval) is_meta_format_rule: bool,
    /// Typed Event Calculus Fluent Ledger (`ECFL`) atoms extracted at ingest time.
    pub(in crate::retrieval) fluent_atoms: Vec<fluent_compiler::FluentAtom>,
    pub(in crate::retrieval) has_temporal: bool,
    pub(in crate::retrieval) has_numeric: bool,
    pub(in crate::retrieval) has_spatial: bool,
    pub(in crate::retrieval) has_causal: bool,
    pub(in crate::retrieval) is_short_question: bool,
    pub(in crate::retrieval) is_standing_policy: bool,
    /// User turn that opens a concrete event, not a rule and not a backchannel.
    pub(in crate::retrieval) is_initiative: bool,
    /// Previous turn in this session with a different role.
    pub(in crate::retrieval) answers: Option<usize>,
    /// Caller & ingest-time RSB edges resolved to `(degree, target)` — strictly backward.
    pub(in crate::retrieval) exact_edges: Vec<(u32, usize)>,
    /// SalienceJoin v2: earlier standing-policy turns this later turn points at.
    pub(in crate::retrieval) policy_backlinks: Vec<usize>,
    /// Backward state-revision / contradiction edges (`t_new -> t_old`).
    pub(in crate::retrieval) supersedes_turns: Vec<usize>,
    pub(in crate::retrieval) stability: f32,
    /// ISO date or HH:MM in the turn text. Character form, not a month name.
    pub(in crate::retrieval) form_clock: bool,
    /// An ASCII digit in the turn text. Number words do not count.
    pub(in crate::retrieval) form_digit: bool,
    /// An @handle, a URL, or a path token.
    pub(in crate::retrieval) form_handle: bool,
    /// A capitalized word of two or more letters that is not sentence-initial.
    pub(in crate::retrieval) form_midcap: bool,
    /// Ingest-time count of mid-sentence capitalized tokens, digits, and quotes (Rung 1 `--no-dump` safe).
    pub(in crate::retrieval) slot_entities: u16,
    /// Clean mid-sentence slot entities excluding first-person pronouns ("I", "I'm", "I've", "I'll", "I'd").
    pub(in crate::retrieval) slot_entities_clean: u16,
    /// Step 9 ingest-time prose shape (`--no-dump` safe): list-marker lines and first game move.
    pub(in crate::retrieval) list_item_count: u8,
    pub(in crate::retrieval) first_move_num: u16,
    /// Step 14 ingest-time closed-class user preference/constraint role-object ids (`prose_body` only).
    pub(in crate::retrieval) role_objs: Vec<u32>,
    pub(in crate::retrieval) raw_links: Vec<TurnLink>,
    /// Self-Plasticizing Strata Conductance (#854): recorded outcome edges `(target_turn_idx, outcome_type, receipt_id)` ingested from `TurnLink`.
    pub(in crate::retrieval) outcome_edges: Vec<(usize, String, String)>,
    /// True when the turn contains an executed structured `[tool_call ...]` receipt block.
    pub(in crate::retrieval) has_tool_call: bool,
    /// True when any `[tool_call <fn>(...)]` in this turn invokes a committed state-mutating CRUD verb.
    pub(in crate::retrieval) tool_has_mutation: bool,
    /// True when any `[tool_call ...]` receipt in this turn returned a rejected/error/failed status.
    pub(in crate::retrieval) tool_has_rejected: bool,
    /// Schema-agnostic JSON boolean key-value pairs `(vocab_id(key_tok), bool_val)` parsed from tool receipts.
    pub(in crate::retrieval) tool_bool_kv: Vec<(u32, bool)>,
    /// Executed `[tool_call <fn>(...)]` function names parsed at ingest time (empty on plain chat).
    pub(in crate::retrieval) tool_names: Vec<String>,
    /// Ingest-time sliding-window within-session coreference entity IDs bound onto anaphoric follow-up turns (`it`, `there`, `he`, `she`, definite NPs) without altering BM25F document lengths.
    pub(in crate::retrieval) coref_entities: Vec<u32>,
    /// Dump-only.
    pub(in crate::retrieval) body: String,
}

pub(in crate::retrieval) struct Stats {
    pub(in crate::retrieval) n: f32,
    pub(in crate::retrieval) df: DetHashMap<u32, u32>,
    pub(in crate::retrieval) avg: [f32; 3],
}

impl Stats {
    #[inline]
    pub(in crate::retrieval) fn n_gt_two(&self) -> bool {
        self.n > 2.0
    }

    #[inline]
    pub(in crate::retrieval) fn n_u64_min2(&self) -> u64 {
        (self.n as u64).max(2)
    }

    #[inline]
    pub(in crate::retrieval) fn avgdl_total_q16(&self) -> u64 {
        let avgdl = self.avg.iter().sum::<f32>().max(1.0);
        crate::retrieval::rank::context::score_to_q16_u64(avgdl).max(65_536)
    }
}

pub(in crate::retrieval) fn stats_of(bags: &[Bag]) -> Stats {
    let mut df: DetHashMap<u32, u32> = DetHashMap::default();
    let mut sum = [0.0f32; 3];
    let mut cnt = [0.0f32; 3];
    for b in bags {
        let mut seen: DetHashSet<u32> = DetHashSet::default();
        for f in 0..3 {
            for (&t, &v) in &b.tf[f] {
                if v > 0.0 {
                    seen.insert(t);
                }
            }
            if b.len[f] > 0.0 {
                sum[f] += b.len[f];
                cnt[f] += 1.0;
            }
        }
        for t in seen {
            *df.entry(t).or_insert(0) += 1;
        }
    }
    Stats {
        n: bags.len() as f32,
        df,
        avg: [
            if cnt[0] > 0.0 { sum[0] / cnt[0] } else { 1.0 },
            if cnt[1] > 0.0 { sum[1] / cnt[1] } else { 1.0 },
            if cnt[2] > 0.0 { sum[2] / cnt[2] } else { 1.0 },
        ],
    }
}

pub(in crate::retrieval) struct HeaderKey {
    pub(in crate::retrieval) tokens: Vec<u32>,
    pub(in crate::retrieval) sessions: Vec<(usize, f32)>,
}

pub(in crate::retrieval) struct Index {
    pub(in crate::retrieval) vocab: Vocab,
    pub(in crate::retrieval) session_ids: Vec<String>,
    pub(in crate::retrieval) session_ts: Vec<i64>,
    pub(in crate::retrieval) session_turns: Vec<Vec<usize>>,
    pub(in crate::retrieval) session_entities: Vec<DetHashSet<u32>>,
    pub(in crate::retrieval) session_content: Vec<DetHashSet<u32>>,
    /// Rarest non-hub content token IDs per session (sorted, up to 32) for GhostLink Ochiai divergence.
    pub(in crate::retrieval) session_rare_nt: Vec<Vec<u32>>,
    /// Backward-only session RSB edges (`later_session -> (degree, earlier_session)`).
    pub(in crate::retrieval) session_rsb_back: Vec<Vec<(u32, usize)>>,
    /// Backward-only session contradiction/supersession edges (`s_new -> s_old`).
    pub(in crate::retrieval) session_supersedes_back: Vec<Vec<usize>>,
    /// Backward-only Temporal Context Episode neighbor (`si -> si - 1` when sharing episode/date anchor).
    pub(in crate::retrieval) session_episode_prev: Vec<Option<usize>>,
    pub(in crate::retrieval) turns: Vec<TurnIx>,
    pub(in crate::retrieval) session_bags: Vec<Bag>,
    pub(in crate::retrieval) turn_own_bags: Vec<Bag>,
    pub(in crate::retrieval) turn_bags: Vec<Bag>,
    /// (session index, first turn position within session, last turn position inclusive)
    pub(in crate::retrieval) windows: Vec<(usize, usize, usize)>,
    pub(in crate::retrieval) window_bags: Vec<Bag>,
    pub(in crate::retrieval) s_stats: Stats,
    pub(in crate::retrieval) t_own_stats: Stats,
    pub(in crate::retrieval) t_stats: Stats,
    pub(in crate::retrieval) w_stats: Stats,
    /// Content-term ids that are the object of a personal constraint ("allergic to X").
    pub(in crate::retrieval) constraint_terms: DetHashSet<u32>,
    /// Compiled SOAR/Rete standing rules for the stratified governing channel (`RankResult.standing_rules`).
    pub(in crate::retrieval) standing_rules: Vec<StandingRule>,
    /// Exact `{Header}\\n{Body}` titles, hashed, for the session bridge.
    pub(in crate::retrieval) header_dict: DetHashMap<u64, Vec<HeaderKey>>,
    pub(in crate::retrieval) header_max_words: usize,
    /// Unique title-case speaker nickname bindings (`Mel` -> `melanie`).
    pub(in crate::retrieval) nicks: SpeakerNickIndex,
    /// Recall cues: per turn, the sorted ids of the kernel tokens (`raw_tokens` + `stem`) of its full content, in a private id space (`cue_vocab`) so the ranker vocabulary is untouched.
    pub(in crate::retrieval) turn_cues: Vec<Vec<u32>>,
    pub(in crate::retrieval) cue_vocab: DetHashMap<String, u32>,
    /// Cue ids that occur in any turn's role / speaker field (structural metadata, not a list).
    pub(in crate::retrieval) role_cues: DetHashSet<u32>,
    /// Sedgewick dense `u32` TokenId inverted postings (sessions, windows, turns).
    pub(in crate::retrieval) s_postings: Vec<Vec<u32>>,
    pub(in crate::retrieval) w_postings: Vec<Vec<u32>>,
    pub(in crate::retrieval) t_postings: Vec<Vec<u32>>,
    /// Private vocabulary ID space for 1-hop ingest WordNet bridge lemmas so `ix.vocab` and all primary BM25F token IDs remain 100% bit-for-bit identical to `main`.
    pub(in crate::retrieval) bridge_vocab: Vocab,
    /// 1-hop WordNet lemma IDs (in `bridge_vocab` ID space) indexed per turn.
    pub(in crate::retrieval) turn_bridge_postings: Vec<Vec<u32>>,
    /// Corpus-learned Positive PMI associations `(partner_id, weight)` over rare content tokens.
    pub(in crate::retrieval) ppmi_neighbors: DetHashMap<u32, Vec<(u32, f32)>>,
    /// O(1) precomputed supersession flag (`true` if any later turn supersedes `ti`).
    pub(in crate::retrieval) turn_superseded: Vec<bool>,
    /// `[W2-028/031]` 64-bit bloom register over durable user-directive turns & their turn indices.
    pub(in crate::retrieval) standing_register: u64,
    pub(in crate::retrieval) standing_directive_turns: Vec<usize>,
    /// User turns explicitly asserting compound personal preferences (`"i prefer"`, `"i'd like to"`, `"i'd rather"`).
    pub(in crate::retrieval) preference_directive_turns: Vec<usize>,
    /// `[#746]` Torrens functional title register & conservation-of-possession spatial log.
    pub(in crate::retrieval) torrens_records: Vec<crate::retrieval::graph::torrens::TorrensRecord>,
    pub(in crate::retrieval) torrens_superseded: Vec<bool>,
    pub(in crate::retrieval) spatial_events: Vec<crate::retrieval::graph::torrens::SpatialEvent>,
    /// Lazy cache for corpus-wide Fellegi-Sunter role-entity aliases.
    pub(in crate::retrieval) fellegi_aliases: OnceLock<Vec<(u32, u32)>>,
    /// Per-speaker standing trait bag (`speaker_lower -> top high-IC (term_id, weight_q16)`), gathered from first-person turns with 2x weight on habitual aspect turns.
    pub(in crate::retrieval) speaker_trait_bags:
        std::collections::BTreeMap<String, Vec<(u32, u64)>>,
    /// True iff at least one indexed turn contains a structured `[tool_call ...]` receipt.
    pub(in crate::retrieval) has_tool_calls: bool,
    /// Lazy KITE upward-cone typed facet index (WordNet 3.1 synsets + Wikidata containers).
    pub(in crate::retrieval) kite: OnceLock<kite_typed::KiteTypedIndex>,
    /// Unsupervised LCseg-PELT epoch index per session (handles timestamp-free longitudinal corpora).
    pub(in crate::retrieval) session_epoch: Vec<u16>,
    /// Start session indices of each PELT-detected thematic epoch.
    pub(in crate::retrieval) epoch_bounds: Vec<(usize, usize)>,
    /// TDT First-Story Detection novelty flux per session in `Q16.16`.
    pub(in crate::retrieval) session_novelty_q16: Vec<u64>,
    /// Compiled Event Calculus Fluent Ledger (`ECFL`) mutual-exclusion state transitions.
    pub(in crate::retrieval) fluent_transitions: Vec<fluent_compiler::FluentTransition>,
}

impl Index {
    pub(in crate::retrieval) fn kite_index(&self) -> &kite_typed::KiteTypedIndex {
        self.kite
            .get_or_init(|| kite_typed::build_kite_typed_index(&self.turns))
    }
}

/// Split a turn's prose from any trailing serialized `[tool_call ...]` receipt lines.
pub(super) fn split_tool_call_receipt(text: &str) -> (&str, Option<&str>) {
    if text.starts_with("[tool_call ") {
        return ("", Some(text));
    }
    if let Some(pos) = text.find("\n[tool_call ") {
        return (&text[..pos], Some(&text[pos + 1..]));
    }
    (text, None)
}
