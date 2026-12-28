use super::{
    Deserialize, HLC_ACTOR_LRU_CAP, HLC_SKEW_TOLERANCE_MS, HashMap, Mutex, OnceLock, PoisonError,
    Serialize, fmt,
};

/// Monotonic Hybrid Logical Clock (HLC) stamp `(wall_ms, logical)` admitted for a write.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct HlcStamp {
    pub wall_ms: u64,
    pub logical: u32,
}

/// Fail-closed clock spoof rejection emitted only when a single actor/connection jumps
/// backward beyond [`HLC_SKEW_TOLERANCE_MS`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClockSpoofRejection {
    pub actor_key: String,
    pub attempted_ms: u64,
    pub max_seen_ms: u64,
    pub tolerance_ms: u64,
}

impl fmt::Display for ClockSpoofRejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "CLOCK_SPOOF_REJECTED: actor '{}' attempted_ts={} < prev_ts={} (tolerance={}ms)",
            self.actor_key, self.attempted_ms, self.max_seen_ms, self.tolerance_ms
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ActorClockSlot {
    pub(super) stamp: HlcStamp,
    pub(super) last_access_tick: u64,
}

/// Per-actor / per-connection bounded-LRU Hybrid Logical Clock verifier.
#[derive(Debug, Clone)]
pub struct ActorHlcClockTable {
    pub(super) entries: HashMap<String, ActorClockSlot>,
    pub(super) access_tick: u64,
    pub(super) capacity: usize,
    pub(super) skew_tolerance_ms: u64,
}

impl Default for ActorHlcClockTable {
    fn default() -> Self {
        Self::new()
    }
}

impl ActorHlcClockTable {
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity_and_skew(HLC_ACTOR_LRU_CAP, HLC_SKEW_TOLERANCE_MS)
    }

    #[must_use]
    pub fn with_capacity_and_skew(capacity: usize, skew_tolerance_ms: u64) -> Self {
        Self {
            entries: HashMap::new(),
            access_tick: 0,
            capacity: capacity.max(1),
            skew_tolerance_ms,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Observe `attempted_ms` for `actor_key`.
    /// - Advances `(wall_ms, 0)` when `attempted_ms > prev.wall_ms`.
    /// - Absorbs minor jitter (`attempted_ms + skew_tolerance_ms >= prev.wall_ms`) via HLC
    ///   `(prev.wall_ms, prev.logical + 1)`.
    /// - Rejects backward jumps exceeding `skew_tolerance_ms` with `CLOCK_SPOOF_REJECTED`.
    pub fn observe(
        &mut self,
        actor_key: &str,
        attempted_ms: u64,
    ) -> Result<HlcStamp, ClockSpoofRejection> {
        let key = if actor_key.trim().is_empty() {
            "anonymous"
        } else {
            actor_key.trim()
        };
        self.access_tick = self.access_tick.saturating_add(1);
        let tick = self.access_tick;

        if let Some(slot) = self.entries.get_mut(key) {
            if attempted_ms > slot.stamp.wall_ms {
                slot.stamp = HlcStamp {
                    wall_ms: attempted_ms,
                    logical: 0,
                };
                slot.last_access_tick = tick;
                return Ok(slot.stamp);
            }
            if attempted_ms.saturating_add(self.skew_tolerance_ms) >= slot.stamp.wall_ms {
                slot.stamp.logical = slot.stamp.logical.saturating_add(1);
                slot.last_access_tick = tick;
                return Ok(slot.stamp);
            }
            return Err(ClockSpoofRejection {
                actor_key: key.to_string(),
                attempted_ms,
                max_seen_ms: slot.stamp.wall_ms,
                tolerance_ms: self.skew_tolerance_ms,
            });
        }

        if self.entries.len() >= self.capacity
            && let Some(lru_key) = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.last_access_tick)
                .map(|(k, _)| k.clone())
        {
            self.entries.remove(&lru_key);
        }

        let stamp = HlcStamp {
            wall_ms: attempted_ms,
            logical: 0,
        };
        self.entries.insert(
            key.to_string(),
            ActorClockSlot {
                stamp,
                last_access_tick: tick,
            },
        );
        Ok(stamp)
    }
}

/// Process-wide per-connection/session actor HLC clock gate (`1,024` LRU cap, `5,000ms` skew tolerance).
pub fn verify_actor_hlc_timestamp(
    actor_key: &str,
    attempted_ms: u64,
) -> Result<HlcStamp, ClockSpoofRejection> {
    static GLOBAL_HLC: OnceLock<Mutex<ActorHlcClockTable>> = OnceLock::new();
    let table = GLOBAL_HLC.get_or_init(|| Mutex::new(ActorHlcClockTable::new()));
    let mut guard = table.lock().unwrap_or_else(PoisonError::into_inner);
    guard.observe(actor_key, attempted_ms)
}
