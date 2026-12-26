/// Closed-class English retrospective vs. prospective temporal polarity on a turn or query.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::retrieval) struct ClosedClassTenseProfile {
    pub(in crate::retrieval) pluperfect_analepsis: bool,
    pub(in crate::retrieval) prospective_prolepsis: bool,
    pub(in crate::retrieval) query_orders_descending: bool,
}

pub(in crate::retrieval) fn inspect_closed_class_tense_tokens(
    tokens: &[&str],
) -> ClosedClassTenseProfile {
    let mut prof = ClosedClassTenseProfile::default();
    let mut prev_had = false;
    let mut has_retro_conn = false;
    let mut has_prosp_conn = false;

    for &raw in tokens {
        if raw.is_empty() {
            continue;
        }
        let w = raw.to_ascii_lowercase();
        // Reichenbach `E < R < S` pluperfect: `had` + closed-class participle/inflectional suffix `-ed`/`-en`.
        if prev_had
            && !matches!(
                w.as_str(),
                "not" | "never" | "already" | "previously" | "earlier"
            )
        {
            if matches!(
                w.as_str(),
                "been" | "done" | "gone" | "made" | "taken" | "begun"
            ) || (w.len() >= 4 && (w.ends_with("ed") || w.ends_with("en")))
            {
                prof.pluperfect_analepsis = true;
            }
            prev_had = false;
        } else if w == "had" {
            prev_had = true;
        }

        if matches!(w.as_str(), "earlier" | "previously" | "already" | "before") {
            has_retro_conn = true;
        }
        if matches!(w.as_str(), "will" | "shall" | "later" | "until" | "finally") {
            has_prosp_conn = true;
        }
    }
    prof.pluperfect_analepsis = prof.pluperfect_analepsis && has_retro_conn && !has_prosp_conn;
    if has_prosp_conn && !has_retro_conn {
        prof.prospective_prolepsis = true;
    }
    // Detect explicit reverse-chronological query polarity ("from last to first").
    for win in tokens.windows(4) {
        if win[0].eq_ignore_ascii_case("from")
            && win[1].eq_ignore_ascii_case("last")
            && win[2].eq_ignore_ascii_case("to")
            && win[3].eq_ignore_ascii_case("first")
        {
            prof.query_orders_descending = true;
        }
    }
    prof
}

/// Closed-class gate for sequence-ordering queries when `eff_it.is_event_sequence` is false.
pub(in crate::retrieval) fn is_closed_class_sequence_order_query(query: &str) -> bool {
    let ql = query.to_ascii_lowercase();
    if ql.contains("order of the")
        || ql.contains("order in which")
        || ql.contains("what order")
        || ql.contains("which order")
        || ql.contains("sequence of")
        || ql.contains("chronological")
    {
        return true;
    }
    let mut seq_conns = 0usize;
    let mut has_span = false;
    let mut has_order_token = false;
    for raw in query.split(|c: char| !c.is_ascii_alphanumeric()) {
        if raw.is_empty() {
            continue;
        }
        let w = raw.to_ascii_lowercase();
        if matches!(
            w.as_str(),
            "first" | "then" | "finally" | "before" | "after"
        ) {
            seq_conns += 1;
        }
        if matches!(w.as_str(), "throughout" | "across") {
            has_span = true;
        }
        if matches!(
            w.as_str(),
            "order" | "chronological" | "timeline" | "sequence" | "progression"
        ) {
            has_order_token = true;
        }
    }
    (seq_conns >= 2 && has_span) || (has_order_token && (has_span || seq_conns >= 1))
}
