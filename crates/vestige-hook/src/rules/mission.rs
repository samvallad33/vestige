//! Inert mission contract compatibility definitions (`FP-25` file-deletion Stop trap removed).

use std::path::Path;

use serde::{Deserialize, Serialize};

pub const MAX_MISSION_STOP_BLOCKS: u32 = 2;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MissionContract {
    pub session_id: String,
    pub cwd: String,
    pub prompt_excerpt: String,
    pub required_deleted_paths: Vec<String>,
    #[serde(default)]
    pub required_net_loc_negative: bool,
    #[serde(default)]
    pub stop_blocks: u32,
    #[serde(default)]
    pub max_stop_blocks: u32,
    pub active: bool,
    pub created_at: String,
}

#[must_use]
pub fn extract_deletion_targets(_prompt: &str, _cwd: &Path) -> Vec<String> {
    Vec::new()
}

#[must_use]
pub fn prompt_requires_net_loc_shrink(_prompt: &str, _has_concrete_targets: bool) -> bool {
    false
}

#[must_use]
pub fn capture_mission_from_prompt(
    _dir: &Path,
    _session_id: &str,
    _cwd: &str,
    _prompt: &str,
    _created_at: impl Into<String>,
) -> Option<MissionContract> {
    None
}

#[must_use]
pub fn verify_mission_on_stop(_dir: &Path, _session_id: &str) -> Option<String> {
    None
}
