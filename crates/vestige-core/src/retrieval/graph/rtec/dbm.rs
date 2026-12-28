use super::*;

// 4. CANONICAL DIFFERENCE BOUND MATRIX (DBM) + ALLEN ORD-HORN + TIMEX3

/// Allen ORD-Horn query relation compiled into DBM difference constraints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AllenQueryRel {
    /// `Allen ¬(before ∨ after)`: `start_ev <= end_q` and `start_q <= end_ev`.
    Overlap,
    /// `Allen before`: `end_ev <= start_q`.
    Before,
    /// `Allen after`: `end_q <= start_ev`.
    After,
}

/// Allocate an `n x n` canonical DBM initialized to `DBM_INF` with `0` on the diagonal.
pub(super) fn dbm_init(n: usize) -> Vec<i64> {
    let mut d = vec![DBM_INF; n * n];
    for i in 0..n {
        d[i * n + i] = 0;
    }
    d
}

/// Incremental `O(n^2)` tropical `(min, +)` DBM constraint addition & closure.
pub(in crate::retrieval) fn dbm_add_constraint_and_close(
    d: &mut [i64],
    n: usize,
    i: usize,
    j: usize,
    c: i64,
) -> bool {
    if n == 0 || i >= n || j >= n || d.len() < n * n {
        return false;
    }
    if i == j && c < 0 {
        d[i * n + i] = c;
        return false;
    }
    if c >= d[i * n + j] {
        return true;
    }
    d[i * n + j] = c;
    for u in 0..n {
        let dui = d[u * n + i];
        if dui >= DBM_INF {
            continue;
        }
        let via_ui = dui.saturating_add(c);
        for v in 0..n {
            let djv = d[j * n + v];
            if djv >= DBM_INF {
                continue;
            }
            let cand = via_ui.saturating_add(djv);
            if cand < d[u * n + v] {
                d[u * n + v] = cand;
            }
        }
        if d[u * n + u] < 0 {
            return false;
        }
    }
    true
}

/// Check Allen ORD-Horn temporal consistency between event interval `[ev_l, ev_u]` and query interval `[q_l, q_u]` via a 5-node canonical DBM: `0 = x_0 (reference clock)`, `1 = start_ev`, `2 = end_ev`, `3 = start_q`, `4 = end_q`.
pub(super) fn dbm_check_turn_vs_query(
    ev_l: i64,
    ev_u: i64,
    q_l: i64,
    q_u: i64,
    rel: AllenQueryRel,
) -> bool {
    let ev_hi = ev_u.max(ev_l);
    let q_hi = q_u.max(q_l);
    let mut d = dbm_init(5);

    // Fix event interval endpoints relative to reference clock x_0 = 0: start_ev - x_0 <= ev_l, x_0 - start_ev <= -ev_l end_ev - x_0 <= ev_hi, x_0 - end_ev <= -ev_hi
    if !dbm_add_constraint_and_close(&mut d, 5, 1, 0, ev_l)
        || !dbm_add_constraint_and_close(&mut d, 5, 0, 1, ev_l.saturating_neg())
        || !dbm_add_constraint_and_close(&mut d, 5, 2, 0, ev_hi)
        || !dbm_add_constraint_and_close(&mut d, 5, 0, 2, ev_hi.saturating_neg())
        || !dbm_add_constraint_and_close(&mut d, 5, 1, 2, 0)
    {
        return false;
    }

    // Fix query interval endpoints relative to reference clock x_0 = 0:
    if !dbm_add_constraint_and_close(&mut d, 5, 3, 0, q_l)
        || !dbm_add_constraint_and_close(&mut d, 5, 0, 3, q_l.saturating_neg())
        || !dbm_add_constraint_and_close(&mut d, 5, 4, 0, q_hi)
        || !dbm_add_constraint_and_close(&mut d, 5, 0, 4, q_hi.saturating_neg())
        || !dbm_add_constraint_and_close(&mut d, 5, 3, 4, 0)
    {
        return false;
    }

    // Compile Allen ORD-Horn relation into difference constraints:
    match rel {
        AllenQueryRel::Overlap => {
            dbm_add_constraint_and_close(&mut d, 5, 1, 4, 0)
                && dbm_add_constraint_and_close(&mut d, 5, 3, 2, 0)
        }
        AllenQueryRel::Before => dbm_add_constraint_and_close(&mut d, 5, 2, 3, 0),
        AllenQueryRel::After => dbm_add_constraint_and_close(&mut d, 5, 4, 1, 0),
    }
}

/// Intersection-over-event-span tightness score in `Q16.16` (`0` when DBM is inconsistent).
pub(in crate::retrieval) fn dbm_temporal_match_q16(
    ev_l: i64,
    ev_u: i64,
    q_l: i64,
    q_u: i64,
    consistent: bool,
) -> i64 {
    if !consistent {
        return 0;
    }
    let ev_hi = ev_u.max(ev_l);
    let q_hi = q_u.max(q_l);
    let inter = (ev_hi.min(q_hi) - ev_l.max(q_l)).max(0) as i128;
    if inter == 0 {
        // Consistent under strict Allen Before/After with non-overlapping endpoints: reward proximity inversely with distance from the boundary.
        let gap_days = ((ev_l.max(q_l) - ev_hi.min(q_hi)).max(0) / SECS_PER_DAY).clamp(0, 365);
        return ((ONE * (365 - gap_days)) / 365).max(ONE >> 3);
    }
    let ev_span = (ev_hi - ev_l).max(1) as i128;
    let q_span = (q_hi - q_l).max(1) as i128;
    let cov_q16 = ((inter << 16) / ev_span).clamp(0, i128::from(ONE)) as i64;
    let tightness_bonus = (((inter << 16) / q_span).clamp(0, i128::from(ONE)) as i64) >> 2;
    cov_q16.saturating_add(tightness_bonus)
}

/// Pure integer Howard Hinnant civil `(year, month, day)` -> Unix seconds at `00:00:00 UTC`.
pub(super) fn ymd_to_epoch_secs(year: i32, month: u32, day: u32) -> i64 {
    let m = month.clamp(1, 12) as i64;
    let d = day.clamp(1, 31) as i64;
    let y = i64::from(year) - i64::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    days.saturating_mul(SECS_PER_DAY)
}

/// Compute half-open month span `[start, next_month_start)` in Unix seconds.
pub(super) fn month_span_secs(year: i32, month: u32) -> (i64, i64) {
    let m = month.clamp(1, 12);
    let start = ymd_to_epoch_secs(year, m, 1);
    let (ny, nm) = if m == 12 {
        (year + 1, 1)
    } else {
        (year, m + 1)
    };
    let end = ymd_to_epoch_secs(ny, nm, 1);
    (start, end)
}

/// Pure integer year extraction from Unix seconds.
pub(super) fn epoch_secs_to_year(ts: i64) -> i32 {
    let z = ts.div_euclid(SECS_PER_DAY) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (y + i64::from(m <= 2)) as i32
}

/// Closed-class small English cardinal numeral parser.
pub(super) fn parse_small_qty(tok: &str) -> Option<i64> {
    if let Ok(v) = tok.parse::<i64>() {
        return (1..=365).contains(&v).then_some(v);
    }
    match tok {
        "a" | "an" | "one" => Some(1),
        "two" | "couple" => Some(2),
        "three" | "few" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        _ => None,
    }
}

/// Resolve `"past <N> <unit>"` / `"last <N> <unit>"` lookback window anchored at `anchor_ts`.
pub(super) fn extract_past_span_window(tokens: &[String], anchor_ts: i64) -> Option<(i64, i64)> {
    if anchor_ts <= 0 {
        return None;
    }
    for i in 0..tokens.len() {
        if !matches!(tokens[i].as_str(), "past" | "last") {
            continue;
        }
        if i + 2 >= tokens.len() {
            continue;
        }
        let Some(qty) = parse_small_qty(&tokens[i + 1]) else {
            continue;
        };
        let unit_secs = match tokens[i + 2].as_str() {
            "day" | "days" => Some(SECS_PER_DAY),
            "week" | "weeks" => Some(7 * SECS_PER_DAY),
            "month" | "months" => Some(30 * SECS_PER_DAY),
            "year" | "years" => Some(365 * SECS_PER_DAY),
            _ => None,
        };
        if let Some(u) = unit_secs {
            return Some((anchor_ts.saturating_sub(qty.saturating_mul(u)), anchor_ts));
        }
    }
    None
}

/// Resolve inline calendar date tokens (`__DATE__`, `__YM__`, `__MD__`, `__MONTH__`, `__YEAR__`) into a half-open Unix-seconds interval `[start, end)`.
pub(super) fn resolve_inline_calendar_interval(
    text: &str,
    default_year: i32,
) -> Option<(i64, i64)> {
    let toks = inline_date_tokens(text);
    if toks.is_empty() {
        return None;
    }
    for tok in &toks {
        if let Some(ymd) = tok.strip_prefix("__DATE__") {
            let mut it = ymd.split('_');
            if let (Some(ys), Some(ms), Some(ds)) = (it.next(), it.next(), it.next())
                && let (Ok(y), Ok(m), Ok(d)) =
                    (ys.parse::<i32>(), ms.parse::<u32>(), ds.parse::<u32>())
            {
                let s = ymd_to_epoch_secs(y, m, d);
                return Some((s, s + SECS_PER_DAY));
            }
        }
    }
    for tok in &toks {
        if let Some(ym) = tok.strip_prefix("__YM__") {
            let mut it = ym.split('_');
            if let (Some(ys), Some(ms)) = (it.next(), it.next())
                && let (Ok(y), Ok(m)) = (ys.parse::<i32>(), ms.parse::<u32>())
            {
                return Some(month_span_secs(y, m));
            }
        }
    }
    for tok in &toks {
        if let Some(md) = tok.strip_prefix("__MD__") {
            let mut it = md.split('_');
            if let (Some(ms), Some(ds)) = (it.next(), it.next())
                && let (Ok(m), Ok(d)) = (ms.parse::<u32>(), ds.parse::<u32>())
            {
                let s = ymd_to_epoch_secs(default_year, m, d);
                return Some((s, s + SECS_PER_DAY));
            }
        }
    }
    for tok in &toks {
        if let Some(mm) = tok.strip_prefix("__MONTH__")
            && let Ok(m) = mm.parse::<u32>()
        {
            return Some(month_span_secs(default_year, m));
        }
    }
    for tok in &toks {
        if let Some(yy) = tok.strip_prefix("__YEAR__")
            && let Ok(y) = yy.parse::<i32>()
        {
            return Some((ymd_to_epoch_secs(y, 1, 1), ymd_to_epoch_secs(y + 1, 1, 1)));
        }
    }
    None
}

/// Maximum valid timestamp across query date and indexed sessions.
pub(super) fn max_corpus_ts(ix: &Index, q_date: &str) -> i64 {
    let q_ts = parse_date(q_date);
    if q_ts > 0 {
        return q_ts;
    }
    ix.session_ts
        .iter()
        .copied()
        .filter(|&ts| ts > 0)
        .max()
        .unwrap_or(0)
}

/// Extract query temporal constraint window `(q_l, q_u, rel)` anchored against `q_date` / corpus time.
pub(super) fn extract_query_temporal_window(
    ix: &Index,
    q_text: &str,
    q_date: &str,
) -> Option<(i64, i64, AllenQueryRel)> {
    let low = normalize_lower(q_text);
    let q_ts = max_corpus_ts(ix, q_date);
    let default_year = if q_ts > 0 {
        epoch_secs_to_year(q_ts)
    } else {
        2023
    };
    let toks = raw_tokens(q_text);
    let tok_refs: Vec<&str> = toks.iter().map(String::as_str).collect();

    let rel = if (low.contains(" before ")
        || low.contains(" prior to ")
        || low.contains(" earlier than "))
        && !low.contains("before i switched")
        && !low.contains("before i changed")
    {
        AllenQueryRel::Before
    } else if low.contains(" after ") || low.contains(" since ") || low.contains(" following ") {
        AllenQueryRel::After
    } else {
        AllenQueryRel::Overlap
    };

    if let Some((s, e)) = extract_past_span_window(&toks, q_ts) {
        return Some((s, e, AllenQueryRel::Overlap));
    }
    if q_ts > 0
        && let Some((s, e)) = compile_ingest_timex_anchors(&tok_refs, q_ts)
            .into_iter()
            .next()
    {
        return Some((s, e, rel));
    }
    if let Some((s, e)) = resolve_inline_calendar_interval(q_text, default_year) {
        return Some((s, e, rel));
    }
    None
}

/// Anchor a turn's event time interval(s) distinct from its utterance `session_ts`.
pub(super) fn turn_event_intervals(ix: &Index, ti: usize) -> (Vec<(i64, i64)>, bool) {
    let tr = &ix.turns[ti];
    if !tr.resolved_timex.is_empty() {
        return (tr.resolved_timex.clone(), true);
    }
    let sts = ix.session_ts.get(tr.session).copied().unwrap_or(0);
    let default_year = if sts > 0 {
        epoch_secs_to_year(sts)
    } else {
        2023
    };
    if let Some(iv) = resolve_inline_calendar_interval(&tr.body_for_headers, default_year) {
        return (vec![iv], true);
    }
    if sts > 0 {
        let day_start = sts.div_euclid(SECS_PER_DAY) * SECS_PER_DAY;
        return (vec![(day_start, day_start + SECS_PER_DAY)], false);
    }
    (Vec::new(), false)
}

// 5. UNIFIED STAGE-12 ENTRY POINT

/// Compute the query's lowest-DF exact non-stopword group bit (`star_bit`).
pub(super) fn compute_star_bit(ctx: &RankCtx<'_>) -> u64 {
    let mut best: Option<(u32, usize)> = None;
    for qt in &ctx.plan.terms {
        if !qt.exact_hit {
            continue;
        }
        let Some(g) = qt.group else {
            continue;
        };
        if g >= 64 {
            continue;
        }
        let df = ctx.ix.s_stats.df.get(&qt.id).copied().unwrap_or(0);
        if df == 0 {
            continue;
        }
        match best {
            None => best = Some((df, g)),
            Some((bdf, bg)) if df < bdf || (df == bdf && g < bg) => best = Some((df, g)),
            _ => {}
        }
    }
    best.map_or(0, |(_, g)| 1u64 << g)
}

/// Deterministic integer base score in `Q16.16` for candidate turn `ti`.
pub(super) fn candidate_base_q16(ctx: &RankCtx<'_>, ti: usize) -> i64 {
    let b = ctx.base_q16.get(ti).copied().unwrap_or(0);
    if b > 0 {
        return (b.min((i64::MAX / 8) as u64)) as i64;
    }
    if let Some(pos) = ctx.final_turn_indices.iter().position(|&t| t == ti) {
        let rank_bonus = (32usize.saturating_sub(pos)) as i64;
        return rank_bonus.saturating_mul(ONE >> 1);
    }
    0
}

/// Passive FSRS-7 dual-stability working-memory activation for turn `ti` at reference time `now_ts`.
pub(super) fn turn_fsrs7_activation_q16(
    ix: &Index,
    ti: usize,
    now_ts: i64,
    is_wm_query: bool,
) -> i64 {
    let tr = &ix.turns[ti];
    let t_turn = effective_turn_ts(ix, ti);
    let t_elapsed = now_ts.saturating_sub(t_turn).max(0) as u64;

    let mut s_slow_sec = if tr.stability > 0.0 {
        ((tr.stability as u64).max(1)).saturating_mul(SECS_PER_DAY as u64)
    } else {
        DEFAULT_S_SLOW_SEC
    };
    let mut s_fast_sec = DEFAULT_S_FAST_SEC;

    // FSRS-7 contradiction asymmetry: superseded turns immediately contract S_fast <= 0.8 * S_slow / 8.
    if turn_is_superseded(ix, ti) {
        s_fast_sec = (s_fast_sec / 8).min((s_slow_sec * 4) / 5).max(60);
        s_slow_sec = (s_slow_sec / 2).max(SECS_PER_DAY as u64);
    }

    let mut accesses = vec![t_turn];
    for &(_, target) in &tr.exact_edges {
        if target < ix.turns.len() {
            accesses.push(effective_turn_ts(ix, target));
        }
    }
    let bll = actr_bll_q16(now_ts.max(t_turn), &accesses);
    dual_trace_activation_q16(t_elapsed, s_fast_sec, s_slow_sec, bll, is_wm_query)
}

/// Ensure turn `ti` is promoted to `slot` in `final_turn_indices` (bounded by `k`) and optionally sync its session into `final_session_indices` without dropping existing Top-K.
pub(super) fn seat_turn_at_slot(
    final_turns: &mut Vec<usize>,
    final_sessions: Option<&mut Vec<usize>>,
    ix: &Index,
    ti: usize,
    slot: usize,
    k: usize,
) {
    if let Some(pos) = final_turns.iter().position(|&t| t == ti) {
        if pos <= slot {
            return;
        }
        final_turns.remove(pos);
    }
    let ins = slot.min(final_turns.len());
    final_turns.insert(ins, ti);
    final_turns.truncate(k.max(5));

    if let Some(fsess) = final_sessions {
        let si = ix.turns[ti].session;
        let top_cap = 5usize.min(fsess.len());
        if !fsess[..top_cap].contains(&si) {
            if let Some(spos) = fsess.iter().position(|&s| s == si) {
                fsess.remove(spos);
            }
            let sins = slot.min(fsess.len());
            fsess.insert(sins, si);
            fsess.truncate(k.max(5));
        }
    }
}
