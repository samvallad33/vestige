use super::*;

/// Kleinberg (2002) infinite-state burst automaton via zero-exp Viterbi.
pub(in crate::retrieval) fn detect_kleinberg_burst_onsets(positions: &[usize]) -> Vec<bool> {
    let n = positions.len();
    let mut onsets = vec![false; n];
    if n < 3 {
        if n > 0 {
            onsets[0] = true;
        }
        return onsets;
    }
    let m = n - 1;
    let mut gaps = Vec::with_capacity(m);
    let mut total_span: u64 = 0;
    for i in 1..n {
        let g = positions[i].saturating_sub(positions[i - 1]).max(1) as u64;
        gaps.push(g);
        total_span = total_span.saturating_add(g);
    }
    if total_span == 0 {
        onsets[0] = true;
        return onsets;
    }
    // 4 hierarchical burst states (0 = baseline, 1..3 = progressively tighter bursts, s = 2).
    const STATES: usize = 4;
    let g_hat_q16 = (((total_span << 16) / (m as u64)).max(ONE as u64)) as i64;
    let alpha0 = qdiv(ONE, g_hat_q16).max(16);
    let mut alphas = [0i64; STATES];
    let mut ln_alphas = [0i64; STATES];
    for j in 0..STATES {
        let a = (alpha0 << j).min(ONE * 4);
        alphas[j] = a;
        // ln(a / 65536) = ln(a) - ln(65536).
        ln_alphas[j] = ln_u32(a.max(1) as u32) - ln_u32(ONE as u32);
    }
    let tau_step = ln_u32(n.max(2) as u32).max(ONE >> 1);

    let mut dp = vec![[i64::MAX / 4; STATES]; m];
    let mut back = vec![[0usize; STATES]; m];
    for j in 0..STATES {
        let x0 = (gaps[0].min(1024) as i64) << 16;
        let emit = qmul(alphas[j], x0) - ln_alphas[j];
        let jump = (j as i64) * tau_step;
        dp[0][j] = emit + jump;
    }
    for t in 1..m {
        let xt = (gaps[t].min(1024) as i64) << 16;
        for j in 0..STATES {
            let emit = qmul(alphas[j], xt) - ln_alphas[j];
            let mut best_cost = i64::MAX / 4;
            let mut best_prev = 0usize;
            for i in 0..STATES {
                let jump = if j > i {
                    ((j - i) as i64) * tau_step
                } else {
                    0
                };
                let c = dp[t - 1][i].saturating_add(jump);
                if c < best_cost {
                    best_cost = c;
                    best_prev = i;
                }
            }
            dp[t][j] = best_cost.saturating_add(emit);
            back[t][j] = best_prev;
        }
    }

    let mut cur_state = (0..STATES).min_by_key(|&j| dp[m - 1][j]).unwrap_or(0);
    let mut states = vec![0usize; m];
    for t in (0..m).rev() {
        states[t] = cur_state;
        cur_state = back[t][cur_state];
    }

    let mut any_burst = false;
    for t in 0..m {
        if states[t] >= 1 && (t == 0 || states[t - 1] == 0) {
            onsets[t] = true;
            any_burst = true;
        }
    }
    if !any_burst {
        onsets[0] = true;
    }
    onsets
}

/// Closed-class check for meta-discourse summary/ordering request verbs and nouns.
pub(super) fn is_meta_summary_scaffold(w: &str) -> bool {
    const S: &[&str] = &[
        "across", "aspects", "brought", "covered", "list", "order", "overview", "provide", "recap",
        "sequence", "sessions", "summary", "timeline", "walk",
    ];
    const L: &[&str] = &[
        "chronological",
        "comprehensive",
        "conversation",
        "different",
        "discussed",
        "everything",
        "mentioned",
        "progression",
        "summarize",
        "throughout",
    ];
    S.binary_search(&w).is_ok() || L.binary_search(&w).is_ok()
}

/// Closed-class check for gratitude replies and short assistant courtesy acknowledgments carrying no novel substantive topic introduction.
pub(super) fn is_short_courtesy_ack(ix: &Index, ti: usize, novel_q_ic: i64, is_seq: bool) -> bool {
    let tr = &ix.turns[ti];
    let low = tr.body_for_headers.trim_start().to_ascii_lowercase();
    let is_thanks = low.starts_with("thanks")
        || low.starts_with("thank you")
        || low.starts_with("you're welcome")
        || low.starts_with("you\u{2019}re welcome")
        || low.starts_with("hmm, ")
        || low.starts_with("got it");
    if is_thanks && (is_seq || novel_q_ic == 0) {
        return true;
    }
    if tr.field == 0 {
        return false;
    }
    if novel_q_ic > 0 && tr.content.len() >= 14 {
        return false;
    }
    let short_ack_lead = low.starts_with("certainly")
        || low.starts_with("sure!")
        || low.starts_with("sure,")
        || low.starts_with("great job")
        || low.starts_with("that sounds like")
        || low.starts_with("yes, ")
        || low.starts_with("absolutely, it's important");
    (short_ack_lead && novel_q_ic == 0) || (tr.content.len() < 10 && novel_q_ic == 0)
}

/// Compute local TextTiling valley depth for turn `ti` against immediate predecessor turns inside the same session (1 - max lexical overlap in Q16.16).
pub(super) fn local_valley_depth(ix: &Index, ti: usize) -> i64 {
    let tr = &ix.turns[ti];
    if tr.content.is_empty() {
        return 0;
    }
    let si = tr.session;
    let members = &ix.session_turns[si];
    let Some(pos) = members.iter().position(|&x| x == ti) else {
        return ONE >> 1;
    };
    if pos == 0 {
        return ONE;
    }
    let mut max_ov: i64 = 0;
    let start = pos.saturating_sub(2);
    for &prev_ti in &members[start..pos] {
        let prev = &ix.turns[prev_ti];
        if prev.content.is_empty() {
            continue;
        }
        let inter = tr
            .content
            .iter()
            .filter(|id| prev.content.contains(id))
            .count() as i64;
        let denom = tr.content.len().min(prev.content.len()).max(1) as i64;
        let ov = (inter << 16) / denom;
        if ov > max_ov {
            max_ov = ov;
        }
    }
    ONE.saturating_sub(max_ov.min(ONE))
}

/// Jaccard token similarity between two turns in Q16.16 for semantic cluster diversity.
pub(super) fn turn_jaccard(ix: &Index, a: usize, b: usize) -> i64 {
    let ca = &ix.turns[a].content;
    let cb = &ix.turns[b].content;
    if ca.is_empty() || cb.is_empty() {
        return 0;
    }
    let inter = ca.iter().filter(|id| cb.contains(id)).count() as i64;
    let union = (ca.len() + cb.len()) as i64 - inter;
    if union <= 0 { 0 } else { (inter << 16) / union }
}
