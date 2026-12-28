//! Divergent composition lens, cursor codec, spread sampling, and paging for [`GhostSnapshot`].

use std::collections::{HashMap, HashSet};

use crate::store::error::StoreError;

use super::rank::{
    CappedTop, Cursor, LaneSlice, Ranked, Slot, greedy_rounds, intersect_count, pairs, year_month,
};
use super::snapshot::GhostSnapshot;
use super::types::{
    BEYOND_RADIUS, CURSOR_PREFIX, CURSOR_PREFIX_RANKED, DIVERGENT_RADIUS, DivergentEval,
    DivergentPage, DivergentSummary, Lane, PathVia,
};

impl GhostSnapshot<'_> {
    /// Evaluate one pair under the divergent lens, or `None` when ineligible.
    pub fn divergent_eval(&self, first: &str, second: &str) -> Option<DivergentEval> {
        let (&a, &b) = (self.index.get(first)?, self.index.get(second)?);
        self.divergent_eval_idx(a, b)
    }

    fn eligible_idx(&self, a: u32, b: u32) -> bool {
        a != b
            && self.node_in_pool(a)
            && self.node_in_pool(b)
            && !self.linked_idx(a, b)
            && !self.woven_idx(a, b)
    }

    fn divergent_eval_idx(&self, a: u32, b: u32) -> Option<DivergentEval> {
        let (a, b) = (a.min(b), a.max(b));
        if !self.eligible_idx(a, b) {
            return None;
        }
        let (ta, tb) = (self.typed_set(a), self.typed_set(b));
        let shared = intersect_count(&ta, &tb);
        let measured = !ta.is_empty() && !tb.is_empty();
        #[expect(
            clippy::cast_precision_loss,
            reason = "Jaccard/cosine neighborhood cardinality fits well inside 52-bit f64 mantissa"
        )]
        let divergence =
            measured.then(|| 1.0 - shared as f64 / ((ta.len() * tb.len()) as f64).sqrt());
        let (path_min, path, path_via) = match self.distance(a, b, DIVERGENT_RADIUS, false) {
            None => (None, Vec::new(), PathVia::None),
            Some((union_hops, union_path)) => match self.distance(a, b, DIVERGENT_RADIUS, true) {
                Some((typed_hops, typed_path)) if typed_hops == union_hops => {
                    (Some(union_hops), typed_path, PathVia::Typed)
                }
                _ => (Some(union_hops), union_path, PathVia::LegacyInferred),
            },
        };
        let score = divergence
            .map(|value| f64::from(path_min.unwrap_or(BEYOND_RADIUS).min(BEYOND_RADIUS)) * value);
        Some(DivergentEval {
            first_id: (*self.ids.get(a as usize)?).to_string(),
            second_id: (*self.ids.get(b as usize)?).to_string(),
            lane: if measured {
                Lane::Measured
            } else {
                Lane::Juxtaposition
            },
            path_min,
            path,
            path_via,
            typed_neighbor_counts: [ta.len(), tb.len()],
            shared_typed_neighbors: shared,
            divergence,
            score,
        })
    }

    fn filter_fingerprint(&self) -> String {
        let mut body = Vec::from(self.filter.scope.as_deref().unwrap_or("\u{0}*").as_bytes());
        for tag in &self.filter.tags {
            body.push(0x1f);
            body.extend_from_slice(tag.as_bytes());
        }
        blake3::hash(&body)
            .to_hex()
            .as_str()
            .get(..8)
            .unwrap_or_default()
            .to_string()
    }

    fn encode_cursor(&self, cursor: Cursor, ranked: bool) -> String {
        let (s, p, i) = cursor
            .slot
            .map_or((0, 0, 0), |slot| (slot.s, slot.p, slot.i));
        let (head, filter) = (self.head_seq, self.filter_fingerprint());
        if ranked {
            format!(
                "{CURSOR_PREFIX_RANKED}.{head}.{filter}.{}.{}.{s}.{p}.{i}",
                cursor.window, cursor.measured_offset
            )
        } else {
            format!(
                "{CURSOR_PREFIX}.{head}.{filter}.{}.{s}.{p}.{i}",
                cursor.measured_offset
            )
        }
    }

    fn decode_cursor(&self, text: &str, ranked: bool) -> Result<Cursor, StoreError> {
        let bad = || {
            StoreError::InvalidInput(format!(
                "cursor '{text}' is not a GhostLink divergent cursor; omit it to start from the first page"
            ))
        };
        let mut parts: Vec<&str> = text.trim().split('.').collect();
        let (prefix, len) = if ranked {
            (CURSOR_PREFIX_RANKED, 8)
        } else {
            (CURSOR_PREFIX, 7)
        };
        if (ranked && parts.first() == Some(&CURSOR_PREFIX))
            || (!ranked && parts.first() == Some(&CURSOR_PREFIX_RANKED))
        {
            return Err(StoreError::InvalidInput(
                "cursor was issued for a different ranking (per-memory cap or rotating window); omit it to restart".into(),
            ));
        }
        if parts.len() != len || parts.first().copied() != Some(prefix) {
            return Err(bad());
        }
        let window = if ranked {
            let window: usize = parts.remove(3).parse().map_err(|_| bad())?;
            if window > self.windows.len() {
                return Err(bad());
            }
            window
        } else {
            0
        };
        let head: u64 = parts.get(1).ok_or_else(bad)?.parse().map_err(|_| bad())?;
        if head != self.head_seq {
            return Err(StoreError::InvalidInput(format!(
                "stale cursor: it was issued at log seq {head} and the log is now at {}; omit the cursor to restart from the first page",
                self.head_seq
            )));
        }
        if parts.get(2).copied() != Some(self.filter_fingerprint().as_str()) {
            return Err(StoreError::InvalidInput(
                "cursor was issued for a different scope or tag filter; omit it to restart".into(),
            ));
        }
        let number = |at: usize| {
            parts
                .get(at)
                .ok_or_else(bad)?
                .parse::<usize>()
                .map_err(|_| bad())
        };
        let measured_offset = number(3)?;
        let (s, p, i) = (number(4)?, number(5)?, number(6)?);
        let n = self.pool.len();
        if measured_offset as u64 > pairs(n as u64) {
            return Err(bad());
        }
        let slot = if s == 0 {
            None
        } else {
            if p > 1 || i.checked_add(s).is_none_or(|end| end >= n) {
                return Err(bad());
            }
            Some(Slot { s, p, i })
        };
        Ok(Cursor {
            window,
            measured_offset,
            slot,
        })
    }

    fn retention(&self, at: u32) -> f64 {
        self.ids
            .get(at as usize)
            .and_then(|&id| self.store.retrievability_at(id, self.head_clock_ms).ok())
            .flatten()
            .unwrap_or(0.0)
    }

    fn spread_order(&self) -> Vec<u32> {
        let nodes = self.store.node_map();
        let mut members: Vec<(bool, f64, u32)> = self
            .pool
            .iter()
            .map(|&at| {
                (
                    self.weave_degree.get(&at).copied().unwrap_or(0) > 0,
                    self.retention(at),
                    at,
                )
            })
            .collect();
        members.sort_by(|x, y| {
            x.0.cmp(&y.0)
                .then_with(|| y.1.total_cmp(&x.1))
                .then_with(|| x.2.cmp(&y.2))
        });
        let mut bucket_of: HashMap<(&str, &str, (i64, u32)), usize> = HashMap::new();
        let mut buckets: Vec<Vec<u32>> = Vec::new();
        for (_, _, at) in members {
            let Some(record) = self.ids.get(at as usize).and_then(|&id| nodes.get(id)) else {
                continue;
            };
            let key = (
                record.scope.as_str(),
                record.node_type.as_str(),
                year_month(record.created_at_ms),
            );
            let slot = *bucket_of.entry(key).or_insert_with(|| {
                buckets.push(Vec::new());
                buckets.len() - 1
            });
            if let Some(bucket) = buckets.get_mut(slot) {
                bucket.push(at);
            }
        }
        let mut order = Vec::with_capacity(self.pool.len());
        for round in 0.. {
            let before = order.len();
            for bucket in &buckets {
                if let Some(&at) = bucket.get(round) {
                    order.push(at);
                }
            }
            if order.len() == before {
                break;
            }
        }
        order
    }

    fn summary(&self) -> DivergentSummary {
        let mut summary = DivergentSummary {
            pool_size: self.pool.len(),
            ..DivergentSummary::default()
        };
        let mut links: HashMap<(u32, u32), (bool, bool)> = HashMap::new();
        let mut distinct: HashSet<(u32, u32, u16)> = HashSet::new();
        let mut typed_member = 0u64;
        for &a in &self.pool {
            if self.edges_of(a).is_empty() {
                summary.isolated_nodes += 1;
            }
            if self.has_typed_profile(a) {
                typed_member += 1;
            }
            for edge in self.edges_of(a) {
                if edge.to <= a || !self.node_in_pool(edge.to) {
                    continue;
                }
                let entry = links.entry((a, edge.to)).or_insert((false, false));
                if self.is_legacy(edge.kind) {
                    entry.0 = true;
                } else {
                    entry.1 = true;
                }
                if distinct.insert((a, edge.to, edge.kind)) {
                    if self.is_legacy(edge.kind) {
                        summary.legacy_edges_in_pool += 1;
                    }
                    if self.is_typed(edge.kind) {
                        summary.typed_edges_in_pool += 1;
                    }
                }
            }
        }
        summary.nodes_with_typed_profile = usize::try_from(typed_member).unwrap_or(usize::MAX);
        summary.legacy_only_pairs_in_pool = links
            .values()
            .filter(|&&(legacy, other)| legacy && !other)
            .count();
        let mut excluded: HashSet<(u32, u32)> = links.into_keys().collect();
        for &(a, b) in &self.woven {
            if self.node_in_pool(a) && self.node_in_pool(b) {
                excluded.insert((a, b));
            }
        }
        let in_window = |at: u32| {
            self.measured_window
                .get(at as usize)
                .copied()
                .unwrap_or(false)
        };
        let window = self.pool.iter().filter(|&&at| in_window(at)).count() as u64;
        let excluded_measured = excluded
            .iter()
            .filter(|&&(a, b)| in_window(a) && in_window(b))
            .count() as u64;
        summary.measured_members_beyond_cap =
            usize::try_from(typed_member.saturating_sub(window)).unwrap_or(usize::MAX);
        summary.eligible_pairs = pairs(self.pool.len() as u64) - excluded.len() as u64;
        summary.measured_eligible_pairs = pairs(window) - excluded_measured;
        summary.juxtaposition_eligible_pairs =
            summary.eligible_pairs - summary.measured_eligible_pairs;
        summary
    }

    fn scan_window(&self, window: usize, sink: &mut dyn FnMut(Ranked)) -> (u64, usize) {
        let Some(&(i, j)) = self.windows.get(window) else {
            return (0, 0);
        };
        let (Some(left), Some(right)) = (self.blocks.get(i), self.blocks.get(j)) else {
            return (0, 0);
        };
        let sets: HashMap<u32, Vec<u32>> = left
            .iter()
            .chain(if i == j { [].iter() } else { right.iter() })
            .map(|&at| (at, self.typed_set(at)))
            .collect();
        let mut eligible = 0u64;
        let mut scratch = self.scratch.borrow_mut();
        for (at, &a) in left.iter().enumerate() {
            let partners = if i == j {
                left.get(at + 1..).unwrap_or(&[])
            } else {
                right.as_slice()
            };
            if partners.is_empty() {
                continue;
            }
            self.bfs(&mut scratch, a, DIVERGENT_RADIUS, &|_| true, None);
            let mut shared: HashSet<u32> = HashSet::new();
            for &x in sets.get(&a).map_or([].as_slice(), Vec::as_slice) {
                for edge in self.edges_of(x) {
                    if self.is_admitting(edge.kind) && edge.to != a {
                        shared.insert(edge.to);
                    }
                }
            }
            for &b in partners {
                if self.linked_idx(a, b) || self.woven_idx(a, b) {
                    continue;
                }
                eligible += 1;
                let (Some(sa), Some(sb)) = (sets.get(&a), sets.get(&b)) else {
                    continue;
                };
                let common = if shared.contains(&b) {
                    intersect_count(sa, sb)
                } else {
                    0
                };
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "Jaccard/cosine neighborhood cardinality fits well inside 52-bit f64 mantissa"
                )]
                let overlap = common as f64 / ((sa.len() * sb.len()) as f64).sqrt();
                let hops = scratch
                    .distance(b)
                    .unwrap_or(BEYOND_RADIUS)
                    .min(BEYOND_RADIUS);
                sink(Ranked {
                    score: f64::from(hops) * (1.0 - overlap),
                    support: u32::try_from(sa.len().min(sb.len())).unwrap_or(u32::MAX),
                    a: a.min(b),
                    b: a.max(b),
                });
            }
        }
        (eligible, left.len() + if i == j { 0 } else { right.len() })
    }

    fn measured_top(&self, take: usize) -> (Vec<Ranked>, u64, usize) {
        let mut top: CappedTop<Ranked> = CappedTop::new(take, usize::MAX);
        let (eligible, members) = self.scan_window(0, &mut |item| top.offer(item));
        (top.candidates(), eligible, members)
    }

    fn window_slice(&self, window: usize, offset: usize, room: usize, cap: usize) -> LaneSlice {
        let need = offset.saturating_add(room);
        let mut top: CappedTop<Ranked> = CappedTop::new(need, cap);
        let (eligible, members) = self.scan_window(window, &mut |item| top.offer(item));
        let pairs = if cap == usize::MAX {
            top.candidates()
                .into_iter()
                .skip(offset)
                .take(room)
                .collect()
        } else {
            let (sequence, round_ends) = greedy_rounds(top.candidates(), cap, need);
            let stop = round_ends
                .into_iter()
                .find(|&end| end > offset)
                .unwrap_or(sequence.len())
                .min(need);
            sequence
                .get(offset..stop.max(offset))
                .map_or_else(Vec::new, <[Ranked]>::to_vec)
        };
        LaneSlice {
            pairs,
            eligible,
            members,
        }
    }

    fn sample(
        &self,
        order: &[u32],
        start: Option<Slot>,
        need: usize,
        mut used: HashSet<u32>,
    ) -> (Vec<(u32, u32)>, Option<Slot>, u64) {
        let n = order.len();
        let scan_budget = (need as u64 * 64).max(4_096);
        let eval_budget = (need * 16).max(256);
        let mut slot = start.and_then(|slot| slot.normalize(n));
        let mut far: Vec<(u32, u32)> = Vec::new();
        let mut near: Vec<(u32, u64, u32, u32)> = Vec::new();
        let (mut scanned, mut evaluated) = (0u64, 0usize);
        while let Some(at) = slot {
            if far.len() >= need || scanned >= scan_budget || evaluated >= eval_budget {
                break;
            }
            let (Some(&left_at), Some(&right_at)) = (order.get(at.i), order.get(at.i + at.s))
            else {
                break;
            };
            slot = at.next(n);
            scanned += 1;
            if used.contains(&left_at) || used.contains(&right_at) {
                continue;
            }
            let (a, b) = (left_at.min(right_at), left_at.max(right_at));
            if self
                .measured_window
                .get(a as usize)
                .copied()
                .unwrap_or(false)
                && self
                    .measured_window
                    .get(b as usize)
                    .copied()
                    .unwrap_or(false)
            {
                continue;
            }
            if self.linked_idx(a, b) || self.woven_idx(a, b) {
                continue;
            }
            evaluated += 1;
            match self.distance(a, b, DIVERGENT_RADIUS, false) {
                None => {
                    used.insert(a);
                    used.insert(b);
                    far.push((a, b));
                }
                Some((hops, _)) => near.push((hops, scanned, a, b)),
            }
        }
        near.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)));
        let mut chosen = far;
        for (_, _, a, b) in near {
            if chosen.len() >= need {
                break;
            }
            if !used.contains(&a) && !used.contains(&b) {
                used.insert(a);
                used.insert(b);
                chosen.push((a, b));
            }
        }
        (chosen, slot, scanned)
    }

    /// Fetch one divergent page (`measured` lane first, then spread-sampled `juxtaposition` lane).
    pub fn divergent_page(
        &self,
        cursor: Option<&str>,
        limit: usize,
    ) -> Result<DivergentPage, StoreError> {
        self.divergent_page_with(cursor, limit, usize::MAX)
    }

    /// Fetch one divergent page with each memory appearing at most `per_member` times in `measured`.
    pub fn divergent_page_with(
        &self,
        cursor: Option<&str>,
        limit: usize,
        per_member: usize,
    ) -> Result<DivergentPage, StoreError> {
        let limit = limit.max(1);
        let ranked_mode = self.rotating || per_member != usize::MAX;
        let cursor = match cursor.map(str::trim).filter(|text| !text.is_empty()) {
            Some(text) => self.decode_cursor(text, ranked_mode)?,
            None => Cursor {
                window: 0,
                measured_offset: 0,
                slot: Some(Slot::START),
            },
        };
        let mut summary = self.summary();
        summary.measured_windows = self.windows.len();
        summary.measured_window_index = cursor.window;
        let (measured, window, measured_offset, measured_done) = if ranked_mode {
            let (mut window, mut offset) = (cursor.window, cursor.measured_offset);
            let mut measured: Vec<DivergentEval> = Vec::new();
            let mut members = 0;
            while window < self.windows.len() && measured.len() < limit {
                let slice = self.window_slice(window, offset, limit - measured.len(), per_member);
                members += slice.members;
                offset += slice.pairs.len();
                measured.extend(
                    slice
                        .pairs
                        .iter()
                        .filter_map(|item| self.divergent_eval_idx(item.a, item.b)),
                );
                if offset as u64 >= slice.eligible {
                    window += 1;
                    offset = 0;
                    if per_member == usize::MAX || measured.is_empty() {
                        continue;
                    }
                }
                break;
            }
            summary.measured_members_evaluated = members;
            (measured, window, offset, window >= self.windows.len())
        } else {
            let (ranked, measured_total, members) =
                self.measured_top(cursor.measured_offset.saturating_add(limit));
            summary.measured_members_evaluated = members;
            let measured: Vec<DivergentEval> = ranked
                .iter()
                .skip(cursor.measured_offset)
                .take(limit)
                .filter_map(|item| self.divergent_eval_idx(item.a, item.b))
                .collect();
            let offset = cursor.measured_offset + measured.len();
            (measured, 0, offset, offset as u64 >= measured_total)
        };
        let room = limit - measured.len();
        let mut slot = cursor.slot;
        if measured_done && summary.juxtaposition_eligible_pairs == 0 {
            slot = None;
        }
        let mut juxtaposition = Vec::new();
        if measured_done && room > 0 && slot.is_some() {
            let order = self.spread_order();
            let used: HashSet<u32> = if per_member == usize::MAX {
                HashSet::new()
            } else {
                measured
                    .iter()
                    .flat_map(|eval| {
                        [
                            self.index.get(eval.first_id.as_str()).copied(),
                            self.index.get(eval.second_id.as_str()).copied(),
                        ]
                        .into_iter()
                        .flatten()
                    })
                    .collect()
            };
            let (chosen, next, scanned) = self.sample(&order, slot, room, used);
            summary.positions_scanned = scanned;
            slot = next;
            juxtaposition = chosen
                .into_iter()
                .filter_map(|(a, b)| self.divergent_eval_idx(a, b))
                .collect();
        }
        let next_cursor = (!measured_done || slot.is_some()).then(|| {
            self.encode_cursor(
                Cursor {
                    window,
                    measured_offset,
                    slot,
                },
                ranked_mode,
            )
        });
        Ok(DivergentPage {
            head_seq: self.head_seq,
            retention_as_of_ms: self.head_clock_ms,
            measured,
            juxtaposition,
            next_cursor,
            summary,
        })
    }
}
