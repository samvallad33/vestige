use super::*;

pub(super) struct ExactOrderCtx<'a> {
    pub(super) cands: &'a [usize],
    pub(super) session_ids: &'a [String],
    pub(super) pref: &'a [Vec<i64>],
}

pub(super) fn search_exact(
    ectx: &ExactOrderCtx<'_>,
    used: &mut [bool],
    cur: &mut Vec<usize>,
    best_score: &mut i64,
    best_perm: &mut Vec<usize>,
) {
    let m = ectx.cands.len();
    if cur.len() == m {
        let mut sc = 0i64;
        for a in 0..m {
            for b in (a + 1)..m {
                sc = sc.saturating_add(ectx.pref[cur[a]][cur[b]]);
            }
        }
        let tie_better = sc == *best_score
            && cur
                .iter()
                .map(|&i| &ectx.session_ids[ectx.cands[i]])
                .lt(best_perm.iter().map(|&i| &ectx.session_ids[ectx.cands[i]]));
        if sc > *best_score || tie_better {
            *best_score = sc;
            *best_perm = cur.clone();
        }
        return;
    }
    for nxt in 0..m {
        if used[nxt] {
            continue;
        }
        used[nxt] = true;
        cur.push(nxt);
        search_exact(ectx, used, cur, best_score, best_perm);
        cur.pop();
        used[nxt] = false;
    }
}

/// Applies Vilain-Kautz / Verhagen transitive closure on high-confidence precedence arcs, strips any directed cycles via Eades-Lin-Smyth (1993) `GreedyFAS`, and solves exact `m! <= 120` Kendall `tau-b` minimum-violation ranking with deterministic ID tie-breaking.
#[allow(
    clippy::needless_range_loop,
    reason = "indexed 2D preference matrix closure loops cleanly over k_mid, i, j"
)]
pub(in crate::retrieval) fn solve_fabula_fas_kendall_order(
    cands: &[usize],
    session_ids: &[String],
    mut pref: Vec<Vec<i64>>,
) -> Vec<usize> {
    let m = cands.len();
    if m < 2 {
        return cands.to_vec();
    }

    // 1. Bounded Vilain-Kautz point-algebra transitive closure (`a < k` & `k < b` => `a < b`).
    for k_mid in 0..m {
        for i in 0..m {
            if i == k_mid || pref[i][k_mid] < CLOSURE_CONFIDENCE_FLOOR_Q16 {
                continue;
            }
            for j in 0..m {
                if j == i || j == k_mid || pref[k_mid][j] < CLOSURE_CONFIDENCE_FLOOR_Q16 {
                    continue;
                }
                let implied = pref[i][k_mid].min(pref[k_mid][j]) >> 1;
                if pref[i][j] == 0 && pref[j][i] == 0 {
                    pref[i][j] = implied;
                    pref[j][i] = -implied;
                }
            }
        }
    }

    // 2. Eades-Lin-Smyth (1993) `GreedyFAS` linear arrangement seed (`s_left` + `s_right`).
    let mut active = vec![true; m];
    let mut s_left: Vec<usize> = Vec::with_capacity(m);
    let mut s_right_rev: Vec<usize> = Vec::with_capacity(m);
    let mut rem = m;

    while rem > 0 {
        let mut progressed = true;
        while progressed && rem > 0 {
            progressed = false;
            for u in 0..m {
                if !active[u] {
                    continue;
                }
                let has_in = (0..m).any(|v| active[v] && v != u && pref[v][u] > 0);
                if !has_in {
                    active[u] = false;
                    s_left.push(u);
                    rem -= 1;
                    progressed = true;
                }
            }
            for u in (0..m).rev() {
                if !active[u] {
                    continue;
                }
                let has_out = (0..m).any(|v| active[v] && v != u && pref[u][v] > 0);
                if !has_out {
                    active[u] = false;
                    s_right_rev.push(u);
                    rem -= 1;
                    progressed = true;
                }
            }
        }
        if rem == 0 {
            break;
        }
        let mut best_u = 0usize;
        let mut best_delta = i64::MIN;
        let mut first = true;
        for u in 0..m {
            if !active[u] {
                continue;
            }
            let out_w: i64 = (0..m)
                .filter(|&v| active[v] && v != u && pref[u][v] > 0)
                .map(|v| pref[u][v])
                .sum();
            let in_w: i64 = (0..m)
                .filter(|&v| active[v] && v != u && pref[v][u] > 0)
                .map(|v| pref[v][u])
                .sum();
            let delta = out_w.saturating_sub(in_w);
            if first
                || delta > best_delta
                || (delta == best_delta && session_ids[cands[u]] < session_ids[cands[best_u]])
            {
                best_u = u;
                best_delta = delta;
                first = false;
            }
        }
        active[best_u] = false;
        s_left.push(best_u);
        rem -= 1;
    }
    s_right_rev.reverse();
    s_left.extend(s_right_rev);

    // 3. Exact `m! <= 120` Kemeny-Kendall minimum-violation permutation search seeded by `GreedyFAS`.
    let mut best_perm = s_left;
    let mut best_score = 0i64;
    for a in 0..best_perm.len() {
        for b in (a + 1)..best_perm.len() {
            best_score = best_score.saturating_add(pref[best_perm[a]][best_perm[b]]);
        }
    }
    if m <= KENDALL_ORDER_WINDOW {
        let mut used = vec![false; m];
        let mut cur = Vec::with_capacity(m);
        let ectx = ExactOrderCtx {
            cands,
            session_ids,
            pref: &pref,
        };
        search_exact(&ectx, &mut used, &mut cur, &mut best_score, &mut best_perm);
    }

    best_perm.into_iter().map(|idx| cands[idx]).collect()
}
