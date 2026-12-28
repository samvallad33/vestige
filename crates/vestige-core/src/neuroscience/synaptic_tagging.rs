//! Synaptic Tagging and Capture (STC) — retroactive importance consolidation.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};

#[path = "synaptic_tagging/events.rs"]
mod events;
#[path = "synaptic_tagging/system.rs"]
mod system;
#[path = "synaptic_tagging/tag.rs"]
mod tag;
pub use events::*;
pub use system::*;
pub use tag::*;

const DEFAULT_BACKWARD_HOURS: f64 = 9.0;
const DEFAULT_FORWARD_HOURS: f64 = 2.0;
const DEFAULT_TAG_LIFETIME_HOURS: f64 = 12.0;
const DEFAULT_PRP_THRESHOLD: f64 = 0.7;
const DEFAULT_MIN_TAG_STRENGTH: f64 = 0.3;
const DEFAULT_MAX_CLUSTER_SIZE: usize = 50;
